import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import clean_text


def load_interest_triples(
    dataset,
    max_his_num=30,
    output_dir='batch_output',
    lower=1,
    upper=50,
    length_mode='_r',
):
    output_path = Path(output_dir) / f'{dataset}_max{max_his_num}_output.jsonl'
    if not output_path.exists():
        raise FileNotFoundError(f'LLM output file not found: {output_path}')

    rows = []
    with output_path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            answer = json.loads(line)
            uid = int(answer['custom_id'])
            raw_intents = answer['response']['body']['choices'][0]['message']['content']
            clean_intents = [clean_text(it) for it in raw_intents.strip().split(',')]
            for it in clean_intents:
                if not it:
                    continue
                if length_mode == '_r':
                    valid = lower < len(it) <= upper
                else:
                    valid = lower < len(it.split()) <= upper
                if valid:
                    rows.append([uid, it])

    if not rows:
        raise ValueError(f'No valid interests were parsed from {output_path}')
    return pd.DataFrame(rows, columns=['uid', 'interest_text'])


def encode_interest_texts(cluster_type, intents_list):
    if cluster_type == 'fasttext':
        from gensim.models import FastText

        tokenized_data = [intent.lower().split() for intent in intents_list]
        model = FastText(
            sentences=tokenized_data,
            vector_size=100,
            window=5,
            min_count=1,
            sg=1,
            epochs=100,
        )
        embeddings = []
        for tokens in tokenized_data:
            valid_vecs = [model.wv[token] for token in tokens if token in model.wv]
            if valid_vecs:
                vec = np.mean(valid_vecs, axis=0)
            else:
                vec = np.zeros(model.vector_size, dtype=np.float32)
            embeddings.append(vec)
        return np.nan_to_num(np.asarray(embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if cluster_type == 'word2vec':
        from gensim.models import Word2Vec
        from nltk.tokenize import word_tokenize
        import nltk

        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', download_dir='./nltk_data')
            nltk.data.path.append('./nltk_data')

        tokenized_data = [word_tokenize(intent.lower()) for intent in intents_list]
        model = Word2Vec(
            sentences=tokenized_data,
            vector_size=128,
            window=3,
            min_count=1,
            sg=1,
            hs=1,
            epochs=200,
            workers=4,
        )
        embeddings = []
        for tokens in tokenized_data:
            valid_tokens = [t for t in tokens if t in model.wv]
            if valid_tokens:
                vec = np.mean([model.wv[t] for t in valid_tokens], axis=0)
            else:
                vec = np.zeros(model.vector_size, dtype=np.float32)
            embeddings.append(vec)
        return np.nan_to_num(np.asarray(embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if cluster_type == 'st':
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer('./all-MiniLM-L6-v2')
        embeddings = model.encode(intents_list)
        return np.nan_to_num(np.asarray(embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if cluster_type == 'tfidf':
        vectorizer = TfidfVectorizer(max_df=0.8, ngram_range=(1, 2))
        embeddings = vectorizer.fit_transform(intents_list)
        return np.nan_to_num(embeddings.toarray().astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    raise ValueError(f'Unsupported cluster_type: {cluster_type}')


def cluster_interest_embeddings(
    embeddings,
    classify_method='kmeans',
    num_clusters=350,
    min_cluster_size=5,
    min_samples=2,
):
    if classify_method == 'kmeans':
        kmeans = KMeans(n_clusters=num_clusters, n_init=10)
        return kmeans.fit_predict(embeddings)

    if classify_method == 'hdbscan':
        from hdbscan import HDBSCAN

        clusterer = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric='euclidean',
            cluster_selection_method='eom',
        )
        return clusterer.fit_predict(embeddings)

    raise ValueError(f'Unsupported classify_method: {classify_method}')


def build_interest_graph_from_embeddings(
    intent_triples_df,
    embeddings,
    interest_id_base,
    interest_slots,
    classify_method='kmeans',
    num_clusters=350,
    min_cluster_size=5,
    min_samples=2,
):
    cluster_ids = cluster_interest_embeddings(
        embeddings,
        classify_method=classify_method,
        num_clusters=num_clusters,
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )

    work_df = intent_triples_df.copy()
    work_df['cluster_id'] = cluster_ids
    work_df = work_df[work_df['cluster_id'] >= 0].copy()
    if len(work_df) == 0:
        raise ValueError('All interests were marked as noise by the clustering step.')

    user_num = max(int(work_df['uid'].nunique()), 1)
    common_limit = max(int(math.ceil(user_num / 5)), 2)
    cluster_user_freq = work_df.groupby('cluster_id')['uid'].nunique().sort_values(ascending=False)

    preferred = cluster_user_freq[(cluster_user_freq > 1) & (cluster_user_freq < common_limit)]
    if len(preferred) == 0:
        preferred = cluster_user_freq

    selected_clusters = preferred.index.tolist()[:interest_slots]
    if not selected_clusters:
        raise ValueError('No clusters survived interest graph filtering.')

    cluster_to_interest = {
        int(cluster_id): int(interest_id_base + idx)
        for idx, cluster_id in enumerate(selected_clusters)
    }

    work_df = work_df[work_df['cluster_id'].isin(cluster_to_interest)].copy()
    work_df['interest'] = work_df['cluster_id'].map(cluster_to_interest)
    kg_interest = work_df.loc[:, ['uid', 'interest']].drop_duplicates().reset_index(drop=True)
    if len(kg_interest) == 0:
        raise ValueError('Interest graph became empty after remapping cluster ids.')
    return kg_interest
