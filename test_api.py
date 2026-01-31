import requests
import os

# URL of your Flask API
url = "http://127.0.0.1:5000/predict"

# Absolute path to your image (edit this to match your actual file)
image_path = os.path.join(
    r"C:\Users\dell7470\OneDrive\Desktop\machine training",
    "mukimo.jpeg"
)

# Check if the file exists before sending
if not os.path.exists(image_path):
    print(f"❌ Error: Image not found at {image_path}")
else:
    print(f"✅ Found image: {image_path}")

    # Prepare the POST request
    with open(image_path, "rb") as img:
        files = {"image": img}
        data = {"portion_g": 150}  # example portion

        # Send to Flask API
        response = requests.post(url, files=files, data=data)

        # Show results
        try:
            print("✅ Server Response:")
            print(response.json())
        except Exception as e:
            print("⚠️ Could not parse JSON response:")
            print(response.text)
