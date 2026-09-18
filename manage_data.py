from huggingface_hub import HfApi

api = HfApi()

# Historical one-off uploader for references/data. Four-pass benchmark output
# is versioned separately in the nested data/four_pass_ingestion Git checkout.
api.upload_large_folder(
    repo_id="yctree/mem_retrieval",
    repo_type="dataset",
    folder_path="references/data/"
)
