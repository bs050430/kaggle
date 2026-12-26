import kagglehub
def upload_kaggle(path, dataset_slug, version_notes=None, ignore_patterns=None):

    
    kagglehub.dataset_upload(
        f'bum0000/{dataset_slug}',
        path,
        version_notes=version_notes,
        ignore_patterns=ignore_patterns,
    )