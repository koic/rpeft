from ._errors import BackendError, stage

# Hidden files and directories at any depth, matched as huggingface_hub matches them, with * crossing
# directories. Nothing a model or an adapter consists of is hidden, while what is tends to be private:
# .env, .git, .DS_Store, and the checkpoints of an interrupted run in .trainer (see _training._trainer_dir).
IGNORED = [".*", "*/.*"]

# What a push replaces: the weight files and their shard indexes, the configs that say whether the repository holds
# a model or an adapter, and RPEFT's metadata. What this upload does not bring of them is deleted from the repository,
# as an old model.safetensors left beside a new sharded model would be what Transformers loads, an adapter_config.json
# left from an adapter would make it load a merged model pushed after it as that adapter, and metadata left from one
# adapter would be read as that of a plain PEFT adapter pushed after it. The other files of the repository, such as
# images added on the Hub, stay.
REPLACED = [
    "*.safetensors",
    "*.bin",
    "*.safetensors.index.json",
    "*.bin.index.json",
    "config.json",
    "adapter_config.json",
    "rpeft_metadata.json",
]


def push_to_hub(config):
    with stage("hub"):
        from huggingface_hub import HfApi

        repo_id = config["repo_id"]
        private = bool(config.get("private", True))
        # The token comes from huggingface_hub's own lookup (HF_TOKEN, or the one `hf auth login` saved),
        # so it never passes through RPEFT.
        api = HfApi()
        try:
            url = api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
            # create_repo leaves an existing repository as it is, so one that is public would take
            # an upload meant to stay private.
            existing = api.repo_info(repo_id, repo_type="model")
            if bool(existing.private) != private:
                raise BackendError(
                    "hub",
                    "%s already exists and is %s, but the upload was asked to be %s; "
                    "change the repository's visibility or the private: option"
                    % (repo_id, _visibility(existing.private), _visibility(private)),
                )
            commit = api.upload_folder(
                folder_path=config["path"],
                repo_id=repo_id,
                repo_type="model",
                ignore_patterns=IGNORED,
                delete_patterns=REPLACED,
                commit_message="Upload with RPEFT",
            )
        except BackendError:
            raise
        except Exception as error:
            if _unauthenticated(error):
                raise BackendError(
                    "hub",
                    "not logged in to the Hugging Face Hub, or the token may not write to %s: "
                    "set HF_TOKEN or run `hf auth login` (%s)" % (repo_id, type(error).__name__),
                ) from error
            raise

        return {"url": str(url), "private": private, "commit": getattr(commit, "oid", None)}


def _visibility(private):
    return "private" if private else "public"


def _unauthenticated(error):
    if type(error).__name__ == "LocalTokenNotFoundError":
        return True
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None) in (401, 403)
