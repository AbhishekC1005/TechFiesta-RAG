import requests
import json

def test_query():
    url = "http://localhost:8000/query"
    payload = {
        "query": "Checking if API structure is correct",
        "user_id": "test_user_123"
        # Note: top_k is removed
    }
    
    print(f"Sending request to {url}...")
    try:
        response = requests.post(url, json=payload)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("Success!")
            print(f"Answer field present: {'answer' in data}")
            if 'answer' in data:
                print(f"Answer: {data['answer'][:50]}...")
        else:
            print(f"Error: {response.text}")
            
    except Exception as e:
        print(f"Connection failed: {e}")
        print("Make sure the server is running!")

if __name__ == "__main__":
    test_query()
