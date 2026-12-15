"""Extract frozen scOntoFM CLS embeddings for a prepared matched cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from scipy import sparse

from scOntoFM.model import embed_cells, load_model
from scOntoFM.preprocessing import libsize_normalize_csr
from scOntoFM.tokenization import (build_gene_lookup_arrays, get_special_tokens,
                                   load_gene_median_dict, load_token_dictionary,
                                   process_chunk_fully_vectorized)


EXPECTED = {
    "resources/weights/scOntoFM/model.safetensors": "9b4edaf66a7d7c36b16fe4d18e86e2bd0442b0053ebce2157219c37453a5bf6b",
    "resources/weights/scOntoFM/config.json": "a061346f34e5c97c56773bf0d2606403bba9af15af4aaf8db4c11bada4a4d259",
    "resources/vocab/gene_medians.pkl": "d317f2248810a11628bd9bcead2486fa0da73e2e414e5a1c0677925664d10176",
    "resources/vocab/token_dictionary.pkl": "eef05e5fc2e4d6c16ca5d4bdd9c4cf489e1be6f0350e2f6e33beaa5ef93466ed",
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tokens_for_counts(counts, genes, median, vocab):
    if len(set(genes)) != len(genes) or counts.shape[1] != len(genes):
        raise ValueError("Gene IDs must be unique and aligned")
    if not np.isfinite(counts.data).all() or (counts.data < 0).any():
        raise ValueError("Counts must be finite and nonnegative")
    if (np.asarray(counts.sum(axis=1)).ravel() <= 0).any():
        raise ValueError("Cells must have positive library size")
    normalized = libsize_normalize_csr(counts.astype(np.float32), 10000)
    keep = np.array([g in median for g in genes])
    if not keep.any():
        raise ValueError("No genes in scOntoFM median vocabulary")
    selected_genes = np.asarray(genes)[keep]
    medians, tokens = build_gene_lookup_arrays(selected_genes, median, vocab)
    cls, eos = get_special_tokens(vocab)
    result = process_chunk_fully_vectorized(normalized[:, keep].tocsr(), medians, tokens, cls, eos, 2000)
    if any(len(row) < 3 for row in result):
        raise ValueError("A cell has no scOntoFM gene tokens")
    return result, int(keep.sum()), int(sum(g in vocab for g in selected_genes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--model-code", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.smoke < 0:
        parser.error("invalid batch size or smoke count")
    for path, digest in EXPECTED.items():
        if sha(args.model_code / path) != digest:
            raise ValueError(f"Unexpected asset hash: {path}")
    output = args.cohort / ("scontofm_smoke.npz" if args.smoke else "scontofm.npz")
    if output.exists():
        raise FileExistsError(output)
    counts = sparse.load_npz(args.cohort / "counts.npz").tocsr()
    genes = np.load(args.cohort / "genes.npy", allow_pickle=False).astype(str)
    meta = pd.read_csv(args.cohort / "metadata.csv", keep_default_na=False)
    if len(meta) != counts.shape[0] or meta.cell_id.duplicated().any():
        raise ValueError("Cohort IDs must be unique and aligned")
    if args.smoke:
        counts, meta = counts[:args.smoke], meta.iloc[:args.smoke]
    vocab = load_token_dictionary(str(args.model_code / "resources/vocab/token_dictionary.pkl"))
    median = load_gene_median_dict(str(args.model_code / "resources/vocab/gene_medians.pkl"))
    tokens, median_count, vocab_count = tokens_for_counts(counts, genes, median, vocab)
    device = torch.device(args.device)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model, device = load_model(str(args.model_code / "resources/weights/scOntoFM"), device)
    model.requires_grad_(False)
    emb, _ = embed_cells(model, Dataset.from_dict({"input_ids": tokens}), vocab, device,
                         pooling="cls", batch_size=args.batch_size, num_workers=0)
    emb = emb.numpy()
    if emb.shape != (len(meta), 256) or not np.isfinite(emb).all():
        raise ValueError("Invalid scOntoFM embeddings")
    np.savez_compressed(output, embeddings=emb, cell_ids=meta.cell_id.to_numpy(dtype=str))
    (output.with_suffix(".json")).write_text(json.dumps({
        "assets_sha256": EXPECTED, "device": args.device, "batch_size": args.batch_size,
        "input_genes": len(genes), "median_genes": median_count, "token_genes": vocab_count,
        "min_tokens": min(map(len, tokens)), "max_tokens": max(map(len, tokens)),
        "cells": len(meta), "seed": 0, "pooling": "cls",
    }, indent=2) + "\n")
    print(f"Saved {output}: {emb.shape}", flush=True)


if __name__ == "__main__":
    main()
