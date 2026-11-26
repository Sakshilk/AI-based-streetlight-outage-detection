import os
from roboflow import Roboflow

# Replace with your free Roboflow API key (found in Roboflow Account Settings)
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "nXTqBIsjZN3f3mI0uNzk")

def download_streetlight_dataset():
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace("ashishs-workspace-f43gs").project("streetlight-detection-8iznv")
    dataset = project.version(1).download("yolov8")
    print(f"Dataset downloaded to: {dataset.location}")
    return dataset.location

if __name__ == "__main__":
    download_streetlight_dataset()