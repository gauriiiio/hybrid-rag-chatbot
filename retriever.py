from rank_bm25 import BM25Okapi


def build_bm25(chunks):
    corpus = [c.page_content for c in chunks]
    tokenized = [doc.lower().split() for doc in corpus]
    bm25 = BM25Okapi(tokenized)
    return bm25, corpus


def hybrid_search(
    query,
    vectorstore,
    bm25,
    corpus,
    alpha=0.5,
    k=3
):
    # Semantic search
    semantic_results = vectorstore.similarity_search_with_score(query, k=k)

    # Keyword search
    tokenized_query = query.lower().split()
    keyword_scores = bm25.get_scores(tokenized_query)

    fused = []

    for doc, sem_score in semantic_results:
        idx = corpus.index(doc.page_content)
        key_score = keyword_scores[idx]

        sem_norm = 1 / (1 + sem_score)
        final_score = alpha * sem_norm + (1 - alpha) * key_score

        fused.append((doc, final_score))

    fused.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in fused[:k]]
