import requests
import json
import time

BASE_URL = "http://localhost:18790"

def test_memory_system():
    print("🚀 Starting Memory System Integration Test...\n")

    # 1. 存入新記憶 (Remember)
    print("--- Step 1: Storing a new memory about a hobby ---")
    memory_data = {
        "who": ["#who/me"],
        "what": ["#what/hobby", "#what/tea"],
        "when": ["2026-04-29"],
        "where": ["n/a"],
        "why": ["n/a"],
        "summary": "The user loves drinking high-mountain Oolong tea in the morning."
    }
    res = requests.post(f"{BASE_URL}/remember", json=memory_data)
    print(f"Status: {res.json().get('status')}, Summary: {res.json().get('summary')}")

    # 2. 檢索剛剛存入的記憶 (Retrieve)
    print("\n--- Step 2: Retrieving the memory ---")
    query_data = {"prompt": "What kind of tea does the user like?", "k": 3}
    res = requests.post(f"{BASE_URL}/retrieve", json=query_data)
    result = res.json()
    print(f"Found files: {result.get('files')}")
    print(f"Context: {result.get('context')}")

    # 3. 更新同一主題的記憶 (Consolidation/Update)
    # 注意：who, what, where, why 相同，會觸發更新而非建立新檔
    print("\n--- Step 3: Updating the same topic (Memory Consolidation) ---")
    update_data = {
        "who": ["#who/me"],
        "what": ["#what/hobby", "#what/tea"],
        "when": ["2026-04-29"],
        "where": ["n/a"],
        "why": ["n/a"],
        "summary": "The user also started exploring Green tea recently."
    }
    res = requests.post(f"{BASE_URL}/remember", json=update_data)
    print(f"Status: {res.json().get('status')}, Action: Updating existing file")

    # 4. 最終檢索，驗證內容是否已合併
    print("\n--- Step 4: Final verification (Checking if content is merged) ---")
    res = requests.post(f"{BASE_URL}/retrieve", json={"prompt": "Tell me all about my tea habits.", "k": 3})
    result = res.json()
    print(f"Merged Context:\n{result.get('context')}")

    print("\n✅ Test Flow Completed.")

if __name__ == "__main__":
    try:
        test_memory_system()
    except Exception as e:
        print(f"❌ Test failed: {e}")
        print("Ensure the server is running on http://localhost:18790")
