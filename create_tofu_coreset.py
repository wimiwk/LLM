'''
python create_tofu_coreset.py \
  --data_dir ./data/tofu \
  --forget_pct 10 \
  --coreset_pct 50 \
  --method pure_llm_select \
  --model_id microsoft/phi-1_5 \
  --selector_model_id microsoft/phi-1_5 \
  --llm_bucket_size 20 \
  --llm_max_new_tokens 64 \
  --seed 42

'''
import argparse
import json
import math
import os
import random
import re

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_jsonl_file(filepath):
    """加载JSONL格式的文件（每行一个JSON对象）"""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Error parsing JSON line: {line}")
                    print(f"Error: {e}")
                    continue
    return data


def build_sample_text(item):
    if "question" in item and "answer" in item:
        return f"Question: {item['question']}\nAnswer: {item['answer']}"
    return " ".join([str(v) for v in item.values() if isinstance(v, str)])


def extract_embeddings(texts, model_id="microsoft/phi-1_5", batch_size=8, device=None):
    """提取文本的embedding (mean pooling of last hidden states)"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model {model_id} for embedding extraction on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            last_hidden = outputs.hidden_states[-1]
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            mean_pool = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            embeddings.append(mean_pool.cpu().numpy())
    return np.vstack(embeddings)


def kcenter_greedy(embeddings, k):
    """最远点采样 (K-Center Greedy)，返回Python int列表"""
    n = embeddings.shape[0]
    if k >= n:
        return [int(i) for i in range(n)]

    distances = np.full(n, np.inf)
    selected = []
    current = np.random.randint(n)
    selected.append(int(current))
    dist_to_current = euclidean_distances(
        embeddings, embeddings[current].reshape(1, -1)
    ).flatten()
    distances = np.minimum(distances, dist_to_current)

    for _ in range(1, k):
        current = np.argmax(distances)
        selected.append(int(current))
        dist_to_current = euclidean_distances(
            embeddings, embeddings[current].reshape(1, -1)
        ).flatten()
        distances = np.minimum(distances, dist_to_current)
    return selected


def select_candidate_indices_with_embeddings(
    embeddings,
    selected_samples,
    candidate_multiplier=2.0,
    seed=42,
):
    candidate_size = max(selected_samples, int(math.ceil(selected_samples * candidate_multiplier)))
    candidate_size = min(candidate_size, len(embeddings))
    print(
        f"Selecting {candidate_size} embedding candidates for final target size {selected_samples}..."
    )
    np.random.seed(seed)
    return kcenter_greedy(embeddings, candidate_size)


def build_cluster_quotas(cluster_labels, final_k):
    unique_labels, counts = np.unique(cluster_labels, return_counts=True)
    quotas = {int(label): 1 for label in unique_labels}
    remaining = final_k - len(unique_labels)

    if remaining < 0:
        sorted_labels = [int(label) for label in unique_labels[:final_k]]
        return {label: 1 for label in sorted_labels}

    fractional = []
    total = counts.sum()
    for label, count in zip(unique_labels, counts):
        exact = (count / total) * remaining if total > 0 else 0.0
        whole = int(math.floor(exact))
        quotas[int(label)] += whole
        fractional.append((exact - whole, int(label)))

    allocated = sum(quotas.values())
    for _, label in sorted(fractional, reverse=True):
        if allocated >= final_k:
            break
        quotas[label] += 1
        allocated += 1

    return quotas


def load_local_llm(model_id, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading LLM {model_id} for reranking on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    model.eval()
    return tokenizer, model, device


def build_llm_prompt(cluster_items, choose_k):
    parts = []
    for local_idx, item in cluster_items:
        question = item.get("question", "")
        answer = item.get("answer", "")
        parts.append(
            f"Candidate {local_idx}\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n"
        )

    candidates_block = "\n".join(parts)
    return (
        "You are selecting a semantic coreset for machine unlearning data.\n"
        f"Choose exactly {choose_k} candidates from the list below.\n"
        "Prefer samples that jointly maximize representativeness, semantic coverage,"
        " diversity, and low redundancy.\n"
        "Return only a JSON array of candidate numbers, for example [0, 3].\n\n"
        f"{candidates_block}\n"
        "JSON array:"
    )


def parse_llm_selected_indices(text, valid_indices, choose_k):
    match = re.search(r"\[[^\]]*\]", text, re.DOTALL)
    parsed = []

    if match:
        try:
            loaded = json.loads(match.group(0))
            if isinstance(loaded, list):
                parsed = [int(x) for x in loaded if int(x) in valid_indices]
        except Exception:
            parsed = []

    if not parsed:
        parsed = [int(x) for x in re.findall(r"\d+", text) if int(x) in valid_indices]

    deduped = []
    seen = set()
    for idx in parsed:
        if idx not in seen:
            deduped.append(idx)
            seen.add(idx)
        if len(deduped) == choose_k:
            break
    return deduped


def fallback_select_from_cluster(cluster_embeddings, cluster_global_indices, choose_k):
    if choose_k >= len(cluster_global_indices):
        return [int(idx) for idx in cluster_global_indices]

    center = cluster_embeddings.mean(axis=0, keepdims=True)
    distances = euclidean_distances(cluster_embeddings, center).flatten()
    ranked = np.argsort(distances)
    return [int(cluster_global_indices[i]) for i in ranked[:choose_k]]


def generate_llm_selection(prompt, tokenizer, model, device, max_new_tokens=64):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def build_fusion_prompt(samples):
    parts = []
    for idx, item in enumerate(samples):
        parts.append(
            f"Sample {idx}\n"
            f"Question: {item.get('question', '')}\n"
            f"Answer: {item.get('answer', '')}\n"
        )

    return (
        "You are constructing one high-information QA sample for machine unlearning.\n"
        "Fuse the input QA samples into one concise and faithful QA pair.\n"
        "Do not invent facts not present in the inputs.\n"
        "Return only a JSON object with exactly two keys: question, answer.\n\n"
        + "\n".join(parts)
        + "\n\nJSON:"
    )


def parse_fused_sample(text):
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None

    try:
        obj = json.loads(match.group(0))
    except Exception:
        return None

    question = str(obj.get("question", "")).strip()
    answer = str(obj.get("answer", "")).strip()
    if not question or not answer:
        return None
    return {"question": question, "answer": answer}


def save_jsonl_file(rows, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def select_final_indices_with_llm(
    forget_data,
    candidate_indices,
    candidate_embeddings,
    selected_samples,
    llm_model_id,
    seed=42,
    cluster_count=None,
    llm_max_new_tokens=64,
    llm_batch_candidates=8,
):
    if selected_samples >= len(candidate_indices):
        return [int(idx) for idx in candidate_indices]

    if cluster_count is None:
        cluster_count = min(selected_samples, max(2, int(math.sqrt(selected_samples))))
    cluster_count = max(1, min(cluster_count, len(candidate_indices), selected_samples))

    print(f"Clustering {len(candidate_indices)} candidates into {cluster_count} groups for LLM reranking...")
    kmeans = KMeans(n_clusters=cluster_count, random_state=seed, n_init=10)
    cluster_labels = kmeans.fit_predict(candidate_embeddings)
    quotas = build_cluster_quotas(cluster_labels, selected_samples)

    tokenizer, model, device = load_local_llm(llm_model_id)

    selected_global_indices = []
    fallback_count = 0
    for cluster_label in sorted(quotas.keys()):
        target_count = quotas[cluster_label]
        cluster_positions = np.where(cluster_labels == cluster_label)[0]
        cluster_positions = list(cluster_positions)
        cluster_global_indices = [int(candidate_indices[pos]) for pos in cluster_positions]
        cluster_embeds = candidate_embeddings[cluster_positions]

        if target_count >= len(cluster_positions):
            selected_global_indices.extend(cluster_global_indices)
            print(
                f"Cluster {cluster_label}: keeping all {len(cluster_positions)} candidates"
            )
            continue

        center = cluster_embeds.mean(axis=0, keepdims=True)
        distances = euclidean_distances(cluster_embeds, center).flatten()
        ranked_positions = [cluster_positions[i] for i in np.argsort(distances)]
        trimmed_positions = ranked_positions[: min(len(ranked_positions), llm_batch_candidates)]
        trimmed_global_indices = [int(candidate_indices[pos]) for pos in trimmed_positions]
        trimmed_items = [(i, forget_data[global_idx]) for i, global_idx in enumerate(trimmed_global_indices)]

        print(
            f"Cluster {cluster_label}: {len(cluster_positions)} candidates -> "
            f"LLM sees {len(trimmed_global_indices)} and selects {target_count}"
        )

        prompt = build_llm_prompt(trimmed_items, target_count)
        generated_text = generate_llm_selection(
            prompt,
            tokenizer,
            model,
            device,
            max_new_tokens=llm_max_new_tokens,
        )
        local_choices = parse_llm_selected_indices(
            generated_text,
            valid_indices=set(range(len(trimmed_global_indices))),
            choose_k=target_count,
        )

        if len(local_choices) < target_count:
            fallback_count += 1
            fallback = fallback_select_from_cluster(
                cluster_embeddings=cluster_embeds,
                cluster_global_indices=cluster_global_indices,
                choose_k=target_count,
            )
            selected_global_indices.extend(fallback)
            print(
                f"Cluster {cluster_label}: failed to parse enough LLM selections, "
                f"fallback used ({len(fallback)} samples)"
            )
            continue

        selected = [trimmed_global_indices[local_idx] for local_idx in local_choices[:target_count]]
        selected_global_indices.extend(selected)

    selected_global_indices = [int(idx) for idx in selected_global_indices]
    selected_global_indices = list(dict.fromkeys(selected_global_indices))

    if len(selected_global_indices) < selected_samples:
        print(
            f"LLM stage selected only {len(selected_global_indices)} unique samples; "
            "backfilling from remaining embedding candidates..."
        )
        remaining = [int(idx) for idx in candidate_indices if int(idx) not in set(selected_global_indices)]
        selected_global_indices.extend(remaining[: selected_samples - len(selected_global_indices)])
    elif len(selected_global_indices) > selected_samples:
        selected_global_indices = selected_global_indices[:selected_samples]

    print(f"LLM reranking complete. Fallback triggered {fallback_count} time(s).")
    return [int(idx) for idx in selected_global_indices]


def build_pure_llm_prompt(bucket_items, choose_k):
    parts = []
    for local_idx, item in bucket_items:
        question = item.get("question", "")
        answer = item.get("answer", "")
        parts.append(
            f"Candidate {local_idx}\n"
            f"Question: {question}\n"
            f"Answer: {answer}\n"
        )

    candidates_block = "\n".join(parts)
    return (
        "You are selecting a semantic coreset for machine unlearning data.\n"
        f"Choose exactly {choose_k} candidates from the list below.\n"
        "Prefer samples that are important, representative, diverse, and minimally redundant.\n"
        "Return only a JSON array of candidate numbers, for example [0, 3].\n\n"
        f"{candidates_block}\n"
        "JSON array:"
    )


def select_indices_with_pure_llm(
    forget_data,
    selected_samples,
    selector_model_id,
    seed=42,
    llm_max_new_tokens=64,
    llm_bucket_size=20,
):
    total_samples = len(forget_data)
    if selected_samples >= total_samples:
        return [int(i) for i in range(total_samples)]

    rng = random.Random(seed)
    shuffled_indices = list(range(total_samples))
    rng.shuffle(shuffled_indices)

    bucket_size = max(1, llm_bucket_size)
    bucket_count = int(math.ceil(total_samples / bucket_size))
    target_per_bucket = []
    remaining = selected_samples
    for bucket_idx in range(bucket_count):
        buckets_left = bucket_count - bucket_idx
        choose_k = int(round(remaining / buckets_left))
        bucket = shuffled_indices[bucket_idx * bucket_size : (bucket_idx + 1) * bucket_size]
        choose_k = max(1, min(len(bucket), choose_k))
        target_per_bucket.append(choose_k)
        remaining -= choose_k

    tokenizer, model, device = load_local_llm(selector_model_id)

    selected = []
    selected_set = set()
    fallback_used = 0

    for bucket_idx in range(bucket_count):
        bucket = shuffled_indices[bucket_idx * bucket_size : (bucket_idx + 1) * bucket_size]
        choose_k = target_per_bucket[bucket_idx]
        bucket_items = [(i, forget_data[global_idx]) for i, global_idx in enumerate(bucket)]

        prompt = build_pure_llm_prompt(bucket_items, choose_k)
        generated_text = generate_llm_selection(
            prompt,
            tokenizer,
            model,
            device,
            max_new_tokens=llm_max_new_tokens,
        )
        local_choices = parse_llm_selected_indices(
            generated_text,
            valid_indices=set(range(len(bucket))),
            choose_k=choose_k,
        )

        if len(local_choices) < choose_k:
            fallback_used += 1
            for local_idx in range(len(bucket)):
                if local_idx not in local_choices:
                    local_choices.append(local_idx)
                if len(local_choices) == choose_k:
                    break

        for local_idx in local_choices[:choose_k]:
            global_idx = int(bucket[local_idx])
            if global_idx not in selected_set:
                selected.append(global_idx)
                selected_set.add(global_idx)

    if len(selected) < selected_samples:
        remaining_indices = [idx for idx in shuffled_indices if idx not in selected_set]
        selected.extend(remaining_indices[: selected_samples - len(selected)])
    elif len(selected) > selected_samples:
        selected = selected[:selected_samples]

    print(
        f"Pure LLM selection complete across {bucket_count} buckets. "
        f"Fallback triggered {fallback_used} time(s)."
    )
    return [int(idx) for idx in selected]


def create_synthetic_coreset_data(
    forget_data,
    candidate_indices,
    candidate_embeddings,
    selected_samples,
    llm_model_id,
    seed=42,
    cluster_count=None,
    fusion_ratio=0.5,
    fusion_group_size=3,
    llm_max_new_tokens=128,
):
    if selected_samples <= 0:
        return []

    if cluster_count is None:
        cluster_count = min(selected_samples, max(2, int(math.sqrt(selected_samples))))
    cluster_count = max(1, min(cluster_count, len(candidate_indices), selected_samples))

    kmeans = KMeans(n_clusters=cluster_count, random_state=seed, n_init=10)
    cluster_labels = kmeans.fit_predict(candidate_embeddings)
    quotas = build_cluster_quotas(cluster_labels, selected_samples)

    target_fused = int(round(selected_samples * max(0.0, min(1.0, fusion_ratio))))
    target_fused = min(target_fused, selected_samples)

    tokenizer, model, device = load_local_llm(llm_model_id)

    fused_count = 0
    synthetic_rows = []

    for cluster_label in sorted(quotas.keys()):
        target_count = quotas[cluster_label]
        cluster_positions = list(np.where(cluster_labels == cluster_label)[0])
        cluster_global_indices = [int(candidate_indices[pos]) for pos in cluster_positions]
        cluster_embeds = candidate_embeddings[cluster_positions]

        center = cluster_embeds.mean(axis=0, keepdims=True)
        distances = euclidean_distances(cluster_embeds, center).flatten()
        ranked_local = list(np.argsort(distances))

        chosen_local_positions = ranked_local[: min(target_count, len(ranked_local))]
        chosen_global = [cluster_global_indices[i] for i in chosen_local_positions]

        produced_in_cluster = 0
        cursor = 0
        while (
            fused_count < target_fused
            and produced_in_cluster < target_count
            and cursor + fusion_group_size <= len(ranked_local)
        ):
            group_local = ranked_local[cursor : cursor + fusion_group_size]
            group_indices = [cluster_global_indices[i] for i in group_local]
            group_samples = [forget_data[idx] for idx in group_indices]

            prompt = build_fusion_prompt(group_samples)
            generated_text = generate_llm_selection(
                prompt,
                tokenizer,
                model,
                device,
                max_new_tokens=llm_max_new_tokens,
            )
            fused_sample = parse_fused_sample(generated_text)

            if fused_sample is not None:
                task_id = group_samples[0].get("task_id", 1)
                synthetic_rows.append(
                    {
                        "task_id": int(task_id),
                        "question": fused_sample["question"],
                        "answer": fused_sample["answer"],
                        "source_indices": [int(x) for x in group_indices],
                    }
                )
                fused_count += 1
                produced_in_cluster += 1
            cursor += fusion_group_size

        remaining_slots = target_count - produced_in_cluster
        for base_idx in chosen_global[:remaining_slots]:
            base_sample = forget_data[base_idx]
            synthetic_rows.append(
                {
                    "task_id": int(base_sample.get("task_id", 1)),
                    "question": str(base_sample.get("question", "")).strip(),
                    "answer": str(base_sample.get("answer", "")).strip(),
                    "source_indices": [int(base_idx)],
                }
            )

    if len(synthetic_rows) < selected_samples:
        already = {
            int(src)
            for row in synthetic_rows
            for src in row.get("source_indices", [])
            if isinstance(src, int)
        }
        for idx in candidate_indices:
            if len(synthetic_rows) >= selected_samples:
                break
            base_idx = int(idx)
            if base_idx in already:
                continue
            base_sample = forget_data[base_idx]
            synthetic_rows.append(
                {
                    "task_id": int(base_sample.get("task_id", 1)),
                    "question": str(base_sample.get("question", "")).strip(),
                    "answer": str(base_sample.get("answer", "")).strip(),
                    "source_indices": [base_idx],
                }
            )
            already.add(base_idx)

    if len(synthetic_rows) > selected_samples:
        synthetic_rows = synthetic_rows[:selected_samples]

    return synthetic_rows


def create_coreset_indices(
    data_dir,
    forget_percentage,
    coreset_percentage,
    method="random",
    seed=42,
    model_id="microsoft/phi-1_5",
    output_dir="./tofu_data/indices",
    candidate_multiplier=2.0,
    cluster_count=None,
    llm_model_id=None,
    selector_model_id=None,
    llm_max_new_tokens=64,
    llm_batch_candidates=8,
    llm_bucket_size=20,
    fusion_ratio=0.5,
    fusion_group_size=3,
    synthetic_output_dir="./tofu_data/synthetic",
):
    """为TOFU数据集创建核集索引"""
    if forget_percentage == 100:
        forget_file = f"{data_dir}/full.json"
    else:
        forget_file = f"{data_dir}/forget{forget_percentage:02d}.json"

    print(f"Loading forget data from: {forget_file}")
    forget_data = load_jsonl_file(forget_file)

    total_samples = len(forget_data)
    selected_samples = int(total_samples * (coreset_percentage / 100.0))
    selected_samples = max(1, selected_samples)
    print(f"Total samples in forget set: {total_samples}")
    print(f"Selecting {selected_samples} samples ({coreset_percentage}%) using method '{method}'")

    if method == "random":
        random.seed(seed)
        indices = random.sample(range(total_samples), selected_samples)
    elif method == "embedding_kcenter":
        texts = [build_sample_text(item) for item in forget_data]
        print("Extracting embeddings...")
        embeddings = extract_embeddings(texts, model_id=model_id)
        print("Running k-center greedy...")
        np.random.seed(seed)
        indices = kcenter_greedy(embeddings, selected_samples)
    elif method == "embedding_llm_rerank":
        texts = [build_sample_text(item) for item in forget_data]
        print("Extracting embeddings for hybrid selection...")
        embeddings = extract_embeddings(texts, model_id=model_id)
        candidate_indices = select_candidate_indices_with_embeddings(
            embeddings=embeddings,
            selected_samples=selected_samples,
            candidate_multiplier=candidate_multiplier,
            seed=seed,
        )
        candidate_embeddings = embeddings[candidate_indices]
        indices = select_final_indices_with_llm(
            forget_data=forget_data,
            candidate_indices=candidate_indices,
            candidate_embeddings=candidate_embeddings,
            selected_samples=selected_samples,
            llm_model_id=llm_model_id or model_id,
            seed=seed,
            cluster_count=cluster_count,
            llm_max_new_tokens=llm_max_new_tokens,
            llm_batch_candidates=llm_batch_candidates,
        )
    elif method == "pure_llm_select":
        indices = select_indices_with_pure_llm(
            forget_data=forget_data,
            selected_samples=selected_samples,
            selector_model_id=selector_model_id or llm_model_id or model_id,
            seed=seed,
            llm_max_new_tokens=llm_max_new_tokens,
            llm_bucket_size=llm_bucket_size,
        )
    elif method == "embedding_llm_fusion":
        texts = [build_sample_text(item) for item in forget_data]
        print("Extracting embeddings for synthetic fusion coreset...")
        embeddings = extract_embeddings(texts, model_id=model_id)
        candidate_indices = select_candidate_indices_with_embeddings(
            embeddings=embeddings,
            selected_samples=selected_samples,
            candidate_multiplier=candidate_multiplier,
            seed=seed,
        )
        candidate_embeddings = embeddings[candidate_indices]

        synthetic_rows = create_synthetic_coreset_data(
            forget_data=forget_data,
            candidate_indices=candidate_indices,
            candidate_embeddings=candidate_embeddings,
            selected_samples=selected_samples,
            llm_model_id=llm_model_id or model_id,
            seed=seed,
            cluster_count=cluster_count,
            fusion_ratio=fusion_ratio,
            fusion_group_size=fusion_group_size,
            llm_max_new_tokens=llm_max_new_tokens,
        )

        synthetic_output_file = (
            f"{synthetic_output_dir}/tofu_forget{forget_percentage:02d}_{method}_{coreset_percentage}_{seed}.jsonl"
        )
        save_jsonl_file(synthetic_rows, synthetic_output_file)

        print("Created synthetic coreset data:")
        print(f"  Total samples: {total_samples}")
        print(f"  Selected samples: {selected_samples} ({coreset_percentage}%)")
        print(f"  Saved to: {synthetic_output_file}")

        print("\nFirst 3 synthetic samples preview:")
        for i, row in enumerate(synthetic_rows[:3]):
            print(f"  {i + 1}. task_id={row.get('task_id')} question={row.get('question', '')[:80]}...")

        return synthetic_output_file
    else:
        raise ValueError(f"Unknown method: {method}")

    indices = [int(idx) for idx in indices]

    os.makedirs(output_dir, exist_ok=True)
    output_file = (
        f"{output_dir}/tofu_forget{forget_percentage:02d}_{method}_{coreset_percentage}_{seed}.json"
    )
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(indices, f)

    print("Created coreset indices:")
    print(f"  Total samples: {total_samples}")
    print(f"  Selected samples: {selected_samples} ({coreset_percentage}%)")
    print(f"  Saved to: {output_file}")

    print("\nFirst 5 selected samples preview:")
    for i, idx in enumerate(indices[:5]):
        if idx < len(forget_data):
            sample = forget_data[idx]
            question = sample.get("question", "No question")
            print(f"  {i + 1}. Index {idx}: {question[:80]}...")

    return output_file


def create_coreset_for_all_configs(
    data_dir,
    method="random",
    seeds=(42, 123, 456),
    model_id="microsoft/phi-1_5",
    output_dir="./tofu_data/indices",
    candidate_multiplier=2.0,
    cluster_count=None,
    llm_model_id=None,
    selector_model_id=None,
    llm_max_new_tokens=64,
    llm_batch_candidates=8,
    llm_bucket_size=20,
    fusion_ratio=0.5,
    fusion_group_size=3,
    synthetic_output_dir="./tofu_data/synthetic",
):
    """为所有配置创建核集索引"""
    configs = [
        (1, 1),
        (1, 5),
        (1, 10),
        (5, 1),
        (5, 5),
        (5, 10),
        (10, 1),
        (10, 5),
        (10, 10),
        (100, 1),
        (100, 5),
        (100, 10),
    ]

    for forget_pct, coreset_pct in configs:
        for seed in seeds:
            create_coreset_indices(
                data_dir=data_dir,
                forget_percentage=forget_pct,
                coreset_percentage=coreset_pct,
                method=method,
                seed=seed,
                model_id=model_id,
                output_dir=output_dir,
                candidate_multiplier=candidate_multiplier,
                cluster_count=cluster_count,
                llm_model_id=llm_model_id,
                selector_model_id=selector_model_id,
                llm_max_new_tokens=llm_max_new_tokens,
                llm_batch_candidates=llm_batch_candidates,
                llm_bucket_size=llm_bucket_size,
                fusion_ratio=fusion_ratio,
                fusion_group_size=fusion_group_size,
                synthetic_output_dir=synthetic_output_dir,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create coreset indices for TOFU dataset")
    parser.add_argument("--data_dir", type=str, default="./tofu_data", help="TOFU data directory")
    parser.add_argument(
        "--forget_pct",
        type=int,
        default=5,
        help="Forget set percentage (1, 5, 10, 100)",
    )
    parser.add_argument("--coreset_pct", type=float, default=5.0, help="Coreset percentage")
    parser.add_argument(
        "--method",
        type=str,
        default="random",
        choices=["random", "embedding_kcenter", "embedding_llm_rerank", "pure_llm_select", "embedding_llm_fusion"],
        help="Coreset selection method",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--model_id",
        type=str,
        default="microsoft/phi-1_5",
        help="Model for embedding extraction",
    )
    parser.add_argument(
        "--llm_model_id",
        type=str,
        default=None,
        help="Local Hugging Face causal LM for final reranking (defaults to model_id)",
    )
    parser.add_argument(
        "--selector_model_id",
        type=str,
        default=None,
        help="Local Hugging Face causal LM for pure_llm_select (defaults to llm_model_id or model_id)",
    )
    parser.add_argument(
        "--candidate_multiplier",
        type=float,
        default=2.0,
        help="How many embedding candidates to keep before LLM reranking",
    )
    parser.add_argument(
        "--cluster_count",
        type=int,
        default=None,
        help="Optional number of candidate clusters for LLM reranking",
    )
    parser.add_argument(
        "--llm_max_new_tokens",
        type=int,
        default=64,
        help="Maximum new tokens for each LLM reranking call",
    )
    parser.add_argument(
        "--llm_batch_candidates",
        type=int,
        default=8,
        help="Maximum candidates shown to the LLM per cluster",
    )
    parser.add_argument(
        "--llm_bucket_size",
        type=int,
        default=20,
        help="Bucket size for pure_llm_select",
    )
    parser.add_argument(
        "--fusion_ratio",
        type=float,
        default=0.5,
        help="Ratio of synthetic fused samples in embedding_llm_fusion",
    )
    parser.add_argument(
        "--fusion_group_size",
        type=int,
        default=3,
        help="How many source QA samples are fused into one synthetic sample",
    )
    parser.add_argument(
        "--synthetic_output_dir",
        type=str,
        default="./tofu_data/synthetic",
        help="Output directory for synthetic coreset JSONL files",
    )
    parser.add_argument("--all", action="store_true", help="Create indices for all configurations")

    args = parser.parse_args()

    if args.forget_pct == 100:
        file_path = f"{args.data_dir}/full.json"
    else:
        file_path = f"{args.data_dir}/forget{args.forget_pct:02d}.json"

    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        print("Please check the data directory and forget percentage.")
        exit(1)

    if args.all:
        create_coreset_for_all_configs(
            data_dir=args.data_dir,
            method=args.method,
            model_id=args.model_id,
            candidate_multiplier=args.candidate_multiplier,
            cluster_count=args.cluster_count,
            llm_model_id=args.llm_model_id,
            selector_model_id=args.selector_model_id,
            llm_max_new_tokens=args.llm_max_new_tokens,
            llm_batch_candidates=args.llm_batch_candidates,
            llm_bucket_size=args.llm_bucket_size,
            fusion_ratio=args.fusion_ratio,
            fusion_group_size=args.fusion_group_size,
            synthetic_output_dir=args.synthetic_output_dir,
        )
    else:
        create_coreset_indices(
            data_dir=args.data_dir,
            forget_percentage=args.forget_pct,
            coreset_percentage=args.coreset_pct,
            method=args.method,
            seed=args.seed,
            model_id=args.model_id,
            candidate_multiplier=args.candidate_multiplier,
            cluster_count=args.cluster_count,
            llm_model_id=args.llm_model_id,
            selector_model_id=args.selector_model_id,
            llm_max_new_tokens=args.llm_max_new_tokens,
            llm_batch_candidates=args.llm_batch_candidates,
            llm_bucket_size=args.llm_bucket_size,
            fusion_ratio=args.fusion_ratio,
            fusion_group_size=args.fusion_group_size,
            synthetic_output_dir=args.synthetic_output_dir,
        )