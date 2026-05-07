import requests
import json
import sys

BASE_URL = "http://127.0.0.1:18790"

def check_health():
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            print("✅ Service is running!")
            return True
        else:
            print(f"❌ Service returned status: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print(f"❌ Could not connect to service at {BASE_URL}")
        print("   Make sure to run: uvicorn main:app --host 127.0.0.1 --port 18790")
        return False

def remember_fact(summary, tags_dict):
    print(f"\n[Action] Remembering: {summary}")
    payload = {
        "who": tags_dict.get("who", ["#who/me"]),
        "what": tags_dict.get("what", ["#what/general"]),
        "when": tags_dict.get("when", ["2026-04-30"]),
        "where": tags_dict.get("where", ["n/a"]),
        "why": tags_dict.get("why", ["n/a"]),
        "summary": summary
    }
    response = requests.post(f"{BASE_URL}/remember", json=payload)
    print(f"Response: {response.json()}")

def retrieve_fact(query):
    print(f"\n[Action] Querying: '{query}'")
    payload = {"prompt": query, "k": 3}
    response = requests.post(f"{BASE_URL}/retrieve", json=payload)
    data = response.json()
    
    if "error" in data:
        print(f"❌ Error: {data['error']}")
        return

    hits = data.get("hits", [])
    print(f"Found {len(hits)} hits:")
    for i, hit in enumerate(hits):
        print(f"  {i+1}. {hit['path']} (Score: {hit['score']:.2f})")
        if "expansion" in hit and hit["expansion"]:
            print(f"     Expansion: {hit['expansion']}")
    
    print("\nContext provided to LLM:")
    print("-" * 40)
    print(data.get("context", "(Empty)"))
    print("-" * 40)

def main():
    if not check_health():
        sys.exit(1)

    print("\n--- Manual Memory Test Tool ---")
    print("1. Remember a new fact")
    print("2. Retrieve memories")
    print("3. Run preset demo")
    print("q. Quit")

    while True:
        choice = input("\nSelect an option: ").strip().lower()
        if choice == '1':
            summary = input("Enter the fact summary: ")
            what = input("Enter what tags (comma separated, e.g. #what/food): ").split(",")
            remember_fact(summary, {"what": [t.strip() for t in what if t.strip()]})
        elif choice == '2':
            query = input("Enter your query: ")
            retrieve_fact(query)
        elif choice == '3':
            # Demo flow
            remember_fact("The user likes eating apples in the park.", {"what": ["#what/food", "#what/hobby"]})
            retrieve_fact("What does the user like to eat?")
        elif choice == 'q':
            break
        else:
            print("Invalid option.")

if __name__ == "__main__":
    main()
