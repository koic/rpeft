import os
import shutil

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


# What an adapter is loaded from. Only these are taken from a repository, by name, whatever else it holds.
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
ADAPTER_METADATA = "rpeft_metadata.json"


def download_adapter(config):
    with stage("hub"):
        repo_id = config["repo_id"]
        files = {ADAPTER_CONFIG: _fetch(repo_id, ADAPTER_CONFIG, config.get("revision"))}
        if files[ADAPTER_CONFIG] is None:
            raise BackendError("model_load", "%s holds no %s, so it is not a LoRA adapter" % (repo_id, ADAPTER_CONFIG))
        # The cached file lies in a directory named after its commit, which the other files are then taken from, so
        # that an upload in between cannot pair the config of one adapter with the weights of another.
        commit = os.path.basename(os.path.dirname(files[ADAPTER_CONFIG]))
        files[ADAPTER_WEIGHTS] = _fetch(repo_id, ADAPTER_WEIGHTS, commit)
        if files[ADAPTER_WEIGHTS] is None:
            # PEFT would look for adapter_model.bin next, a pickle, which can run code as it is read.
            raise BackendError(
                "model_load",
                "%s holds no %s; RPEFT takes the weights of an adapter on the Hub as safetensors alone" % (repo_id, ADAPTER_WEIGHTS),
            )
        files[ADAPTER_METADATA] = _fetch(repo_id, ADAPTER_METADATA, commit)

        # Copies rather than the client's cache itself, which other tools share and which holds links.
        for name, path in files.items():
            if path is not None:
                shutil.copyfile(path, os.path.join(config["output_dir"], name))

        return {"path": config["output_dir"], "commit": commit}


def _fetch(repo_id, name, revision):
    """The path of the file in the client's cache, or None where the repository is known not to hold it."""
    from huggingface_hub import _CACHED_NO_EXIST, hf_hub_download, try_to_load_from_cache
    from huggingface_hub.errors import (
        EntryNotFoundError,
        GatedRepoError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        return hf_hub_download(repo_id, name, revision=revision)
    except LocalEntryNotFoundError as error:
        # A subclass of EntryNotFoundError that says the client could not ask. It remembers what it was told is absent.
        if try_to_load_from_cache(repo_id, name, revision=revision) is _CACHED_NO_EXIST:
            return None
        raise BackendError(
            "hub", "%s of %s is not in the Hugging Face cache, and the Hub could not be reached" % (name, repo_id)
        ) from error
    except EntryNotFoundError:
        return None
    except GatedRepoError as error:
        raise BackendError(
            "hub", "%s asks its users to accept terms: accept them on its page, and log in with `hf auth login`" % repo_id
        ) from error
    except RepositoryNotFoundError as error:
        raise BackendError(
            "hub",
            "%s is neither a directory here nor a repository on the Hugging Face Hub that you can read; "
            "for a private one, set HF_TOKEN or run `hf auth login`" % repo_id,
        ) from error
    except RevisionNotFoundError as error:
        raise BackendError("hub", "%s has no revision %s" % (repo_id, revision)) from error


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
