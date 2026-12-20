import sys; from huggingface_hub import HfApi
folder, repo = sys.argv[1:3]; api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=False)
api.upload_folder(folder_path=folder, repo_id=repo, repo_type="dataset", commit_message="Add dataset")
i = api.dataset_info(repo, files_metadata=True); print(repo, "private" if i.private else "PUBLIC", i.sha, [(s.rfilename, s.size) for s in i.siblings])
