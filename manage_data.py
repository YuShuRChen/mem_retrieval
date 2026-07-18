from huggingface_hub import HfApi

api = HfApi()

# This uploads your entire local 'data' folder to the repo
api.upload_large_folder(
    repo_id="yctree/mem_retrieval",
    repo_type="dataset",
    folder_path="references/data/"
)
