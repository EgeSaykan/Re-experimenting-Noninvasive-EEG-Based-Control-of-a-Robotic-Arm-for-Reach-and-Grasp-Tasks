
import os
import requests

if not (os.path.isdir("data")):
    doi = "10.5061/dryad.nh109"
    files_url = f"https://datadryad.org/api/v2/datasets/{doi}/download"

    response = requests.get(files_url)
    response.raise_for_status()
    files_data = response.json()

    # Create a directory for the dataset
    dataset_dir = f"data"
    os.makedirs(dataset_dir, exist_ok=True)

    # Download each file
    for file_info in files_data.get('data', []):
        file_name = file_info['attributes']['name']
        download_link = file_info['links']['download']
        
        # Skip if no download link is available
        if not download_link:
            continue
            
        file_path = os.path.join(dataset_dir, file_name)
        print(f"Downloading {file_name}...")
        
        file_response = requests.get(download_link)
        file_response.raise_for_status()
        
        with open(file_path, 'wb') as f:
            f.write(file_response.content)

    print(f"Dataset downloaded to {dataset_dir}")




print("Done")