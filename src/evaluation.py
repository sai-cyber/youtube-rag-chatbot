"""Compare RAG settings (chunk size, overlap, retrieval depth) on a fixed test set.

Run from the project folder:
    venv/bin/python -m src.evaluation             # all 12 setups, all questions
    venv/bin/python -m src.evaluation --limit 2 --setups 1   # quick trial
"""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.cost import get_token_usage_for_openai
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (answer_correctness, answer_relevancy, context_precision,
                           context_recall, faithfulness)

from src.config import LLM_MODEL, OPENAI_API_KEY
from src.rag_chain import get_rag_chain
from src.vectorstore import get_embeddings
from src.youtube_loader import get_transcript

CHUNK_SIZES = [500, 1000, 1500]
OVERLAPS = [50, 200]
TOP_KS = [3, 5]

TEST_SET = Path("eval/test_set.json")
TRANSCRIPTS = Path("eval/transcripts")
METRICS = [faithfulness, answer_correctness, answer_relevancy,
           context_precision, context_recall]

JUDGE_PROMPT = """Grade an answer against the reference answer.
Reply with one word: CORRECT if the answer gives the key facts of the reference
and contradicts none of them, otherwise INCORRECT.

Question: {question}
Reference answer: {reference}
Answer to grade: {answer}"""


def load_transcript(video_id: str) -> str:
    # saved locally so every setup uses exactly the same text
    path = TRANSCRIPTS / f"{video_id}.txt"
    if not path.exists():
        TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
        path.write_text(get_transcript(video_id))
    return path.read_text()


def build_stores(video_ids, chunk_size, overlap):
    # one in-memory store per video, so the app's pinecone index is not touched
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    stores = {}
    for video_id in video_ids:
        docs = splitter.create_documents([load_transcript(video_id)])
        stores[video_id] = InMemoryVectorStore.from_documents(docs, get_embeddings())
    return stores


def run_setup(rows, stores, top_k, llm, usage):
    # answer every question, then grade each answer as correct or not
    samples, correct = [], []
    for row in rows:
        docs = stores[row["video_id"]].similarity_search(row["question"], k=top_k)
        # same prompt and model as the app, fed with the chunks found above
        chain = get_rag_chain(RunnableLambda(lambda _, docs=docs: docs))
        answer = chain.invoke(row["question"], config={"callbacks": [usage]})
        verdict = llm.invoke(
            JUDGE_PROMPT.format(answer=answer, **row), config={"callbacks": [usage]}
        ).content
        correct.append(verdict.strip().upper().startswith("CORRECT"))
        samples.append({
            "user_input": row["question"],
            "response": answer,
            "reference": row["reference"],
            "retrieved_contexts": [d.page_content for d in docs],
        })
    return samples, correct


def write_csv(path, records):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--setups", type=int, help="only the first N setups")
    parser.add_argument("--out", default="eval/results", help="output folder")
    args = parser.parse_args()

    rows = json.loads(TEST_SET.read_text())[: args.limit]
    video_ids = sorted({row["video_id"] for row in rows})
    setups = list(product(CHUNK_SIZES, OVERLAPS, TOP_KS))[: args.setups]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    llm = ChatOpenAI(model=LLM_MODEL, api_key=OPENAI_API_KEY, temperature=0)
    usage = UsageMetadataCallbackHandler()
    summary, details, stores = [], [], {}
    ragas_in = ragas_out = 0

    for chunk_size, overlap, top_k in setups:
        print(f"\nchunk_size={chunk_size} overlap={overlap} top_k={top_k}")
        if (chunk_size, overlap) not in stores:
            stores[chunk_size, overlap] = build_stores(video_ids, chunk_size, overlap)

        samples, correct = run_setup(rows, stores[chunk_size, overlap], top_k, llm, usage)
        result = evaluate(
            EvaluationDataset.from_list(samples),
            metrics=METRICS,
            llm=LangchainLLMWrapper(llm),
            embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
            run_config=RunConfig(max_workers=4, timeout=180),
            token_usage_parser=get_token_usage_for_openai,
        )
        tokens = result.total_tokens()
        ragas_in += tokens.input_tokens
        ragas_out += tokens.output_tokens

        setup = {"chunk_size": chunk_size, "overlap": overlap, "top_k": top_k}
        table = result.to_pandas()
        for i, row in enumerate(rows):
            scores = {m.name: table[m.name][i] for m in METRICS}
            details.append({**setup, **row, "answer": samples[i]["response"],
                            "correct": correct[i], **scores})

        accuracy = sum(correct) / len(correct)
        summary.append({
            **setup,
            "accuracy": round(accuracy, 3),
            "error_rate": round(1 - accuracy, 3),
            **{m.name: round(float(table[m.name].mean()), 3) for m in METRICS},
            # scores ragas failed to produce are left out of the averages
            "missing_scores": int(table[[m.name for m in METRICS]].isna().sum().sum()),
        })
        # saved after every setup, so a crash does not lose finished work
        write_csv(out / "summary.csv", summary)
        write_csv(out / "details.csv", details)
        print(summary[-1])

    total_in = ragas_in + sum(u["input_tokens"] for u in usage.usage_metadata.values())
    total_out = ragas_out + sum(u["output_tokens"] for u in usage.usage_metadata.values())
    print(f"\nTokens used: {total_in} input, {total_out} output")
    print(f"Results saved in {out}/")


if __name__ == "__main__":
    main()
