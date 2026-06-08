import os
import random
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Initialize an empty task list or load from CSV safely
CSV_FILE = 'tasks.csv'
if os.path.exists(CSV_FILE):
    tasks = pd.read_csv(CSV_FILE)
else:
    tasks = pd.DataFrame(columns=['description', 'priority'])

# Function to save tasks to a CSV file
def save_tasks():
    tasks.to_csv(CSV_FILE, index=False)

def train_model():
    if len(tasks) >= 2 and tasks['priority'].nunique() > 1:
        vectorizer = CountVectorizer()
        clf = MultinomialNB()
        model = make_pipeline(vectorizer, clf)
        model.fit(tasks['description'], tasks['priority'])
        return model
    return None

# Function to add a task to the list
def add_task(description, priority):
    global tasks
    new_task = pd.DataFrame({'description': [description], 'priority': [priority]})
    tasks = pd.concat([tasks, new_task], ignore_index=True)
    save_tasks()

# Function to remove a task by description
def remove_task(description):
    global tasks
    if description in tasks['description'].values:
        tasks = tasks[tasks['description'] != description]
        save_tasks()
        print("Task removed successfully.")
    else:
        print("Task not found.")

# Function to list all tasks
def list_tasks():
    if tasks.empty:
        print("No tasks available.")
    else:
        print(tasks)

# Function to recommend a task based on machine learning
def recommend_task():
    if tasks.empty:
        print("No tasks available for recommendations.")
        return

    model = train_model()
    
    if model:
        predictions = model.predict(tasks['description'])
        
        ml_high_tasks = [tasks.iloc[i]['description'] for i, pred in enumerate(predictions) if pred == 'High']
        
        if ml_high_tasks:
            random_task = random.choice(ml_high_tasks)
            print(f"Recommended task: {random_task} - Priority: High")
            return
        
    high_priority_tasks = tasks[tasks['priority'] == 'High']
    if not high_priority_tasks.empty:
        random_task = random.choice(high_priority_tasks['description'].values)
        print(f"Recommended task: {random_task} - Priority: High")
    else:
        print("No high-priority tasks available for recommendation.")

# Main menu
while True:
    print("\nTask Management App")
    print("1. Add Task")
    print("2. Remove Task")
    print("3. List Tasks")
    print("4. Recommend Task")
    print("5. Exit")

    choice = input("Select an option: ")

    if choice == "1":
        description = input("Enter task description: ")
        priority = input("Enter task priority (Low/Medium/High): ").capitalize()
        add_task(description, priority)
        print("Task added successfully.")

    elif choice == "2":
        description = input("Enter task description to remove: ")
        remove_task(description)

    elif choice == "3":
        list_tasks()

    elif choice == "4":
        recommend_task()

    elif choice == "5":
        print("Goodbye!")
        break

    else:
        print("Invalid option. Please select a valid option.")