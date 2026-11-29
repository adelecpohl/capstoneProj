import streamlit as st
import chromadb
import numpy as np
import clip
import torch
import torch.nn.functional as F
from search import search

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")

    for col in client.list_collections(): 
        print(col.name, client.get_collection(col.name).count())
    return client.get_collection("segments")

@st.cache_resource
def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, device

@torch.no_grad()
def encode_text(text):
    clip_model, _ = load_clip()
    text_tokens = clip.tokenize([text])
    text_feature = clip_model.encode_text(text_tokens).float()

    # (1 text, 512 features)
    text_embedding = F.normalize(text_feature, p=2, dim=-1)

    # Return the a vector for the embedded text
    #   (512 features, )
    return text_embedding[0].cpu().numpy()


st.title("Family Video Search")

query = st.text_input("Search tapes", placeholder="Enter keywords...")

if query:
    st.write("User had query: ", query)

    # Search Chroma with the query
    result = search(get_collection(), query, encode_text)

    st.write(f"Found {len(result.hits)} results")

    for hit in result.hits:
        meta = hit["metadata"]
        id = hit["id"]
        st.subheader(f"{meta.get('occasion_pred', '?')} · {meta.get('date_int', 'no date')}")
        st.caption(f"Segment ID: {id}")
        st.caption(f"{meta.get('people', '')} · similarity {hit['score']:.2f}")
        st.video(meta["segment_path"], start_time=int(meta.get("start_s", 0)))


