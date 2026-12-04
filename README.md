# Console Project Agent

A standalone Python console application that uses LangChain and LangGraph to interpret natural-language requests for managing projects. Project records are stored in the local `projects.json` file.

## Features

- Create projects, prompting for a project name or customer when either is missing.
- List projects and view, update, rename, or delete projects.
- Store project data as JSON.
- Route requests through a stateful LangGraph workflow.

## Requirements and installation

Use Python 3.10 or later. From the project directory, create and activate a virtual environment, then install the project dependencies:

Install Python (https://www.python.org)

```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt langchain-openai
```
The requirements file installs LangChain, LangGraph, the Ollama integration, and Pydantic. The extra langchain-openai package is also required because the application imports its OpenAI-compatible client even when Ollama is selected.

Check the directory of the file 'requirements.txt' as the location may vary.

## Configure the language model

The application selects its provider using `LLM_PROVIDER`. The default is `ollama`.

### Ollama (default)

Install and start [Ollama](https://ollama.com/), then download the default model:

```bash
ollama pull llama3.1
```

Ollama normally serves requests locally; no API key is required. Set these variables if you want to make the defaults explicit or use another installed model:

```bash
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=llama3.1
```

## Provider and model

The source code defines Ollama with `llama3.1` as the default. These are configuration defaults, not proof of which provider or model was used for a particular run. The repository does not record runtime provider/model usage.

## Run

Please check the location of the file 'main.py'. With the virtual environment active and the selected model service configured, run:

```bash
python main.py
```

Enter requests at the `>` prompt, such as `Create a project called Alpha for customer Acme` or `list projects`. Type `quit` or `exit` to leave. Project data is read from and written to `projects.json` in the current working directory.

On later runs, open Terminal, change to the virpluz_test directory, and activate
the virtual environment before launching:

   cd /path/to/virpluz_test
   source .venv/bin/activate
   python main.py
   
JSON file 'projects.json' appears in main drive. You may change 'DEFAULT_PROJECTS_FILE' in 'project_data.py', which is the variable of the JSON file. You can change the file name and the directory.

## LangGraph workflow

Each console request enters the `parse_intent` node, which uses the configured LLM's structured output (Ollama) to identify the requested action and extract project fields. Conditional routing sends the result to the corresponding create, list, get, update, delete, or fallback handler. Project creation can retain a partial request and ask for missing required details over subsequent turns. Handler responses return to the console, while a `MemorySaver` checkpointer preserves conversational state for the current console run. Project changes are persisted separately by the JSON-backed repository.


## Example console sessions

### Session 1
""""""""""
> create a project called Alpha for customer Acme 
Done. Created project "Alpha" for customer Acme.
> create project Beta for Globex 
Done. Created project "Beta" for customer Globex.
> list projects
Here are your projects (2):
1. Alpha — customer: Acme
2. Beta — customer: Globex
> create a project called Gamma    
Who is the customer?
> Gabriel
Done. Created project "Gamma" for customer Gabriel.
> Create project for a customer Danny
What is the project name?
> ?
That didn't sound like a valid project name. What is the project name? (Or type 'cancel' to stop creating this project.)
> Delta
Done. Created project "Delta" for customer Danny.
> list projects
Here are your projects (4):
1. Alpha — customer: Acme
2. Beta — customer: Globex
3. Gamma — customer: Gabriel
4. Delta — customer: Danny
> exit
Goodbye!
""""""""""

### Session 2
""""""""""
> list projects
Here are your projects (2):
1. Alpha — customer: Acme
2. Beta — customer: Globex
> get 
Please specify which project you want to view (e.g., 'Get project Beta').
> Get project Alpha
Project: Alpha
- Customer: Acme
- Start Date: 2026-11-21
- Location: TBD
- Status: Active
- Notes: None
> Change project Alpha to project Anchor
Done. Updated project "Anchor" (project_name -> 'Anchor').
> Change the customer name from Acme to Anson
Done. Updated project "Anchor" (customer -> 'Anson').
> change notes to Done
Done. Updated project "Anchor" (notes -> 'Done').
> get project Alpha
No project matching 'Alpha' was found.
> get project Anson
No project matching 'Anson' was found.
> get project Anchor
Project: Anchor
- Customer: Anson
- Start Date: 2026-11-21
- Location: TBD
- Status: Active
- Notes: Done
> exit
""""""""""

### Session 3
""""""""""
> list porjects
No projects found. You don't have any saved projects yet—try creating one first (for example: 'Create a project called Alpha for customer Acme').
> create project Alpha for customer Acme
Done. Created project "Alpha" for customer Acme.
> CReate project Beta for customer Globex
Done. Created project "Beta" for customer Globex.
> list projects
Here are your projects (2):
1. Alpha — customer: Acme
2. Beta — customer: Globex
> delete project Alpha
Deleted 1 project(s) with exact name 'Alpha'.
> deleet Bets
No project with exact name 'Bets' was found.
> delete Beta
Deleted 1 project(s) with exact name 'Beta'.
> list projects 
No projects found. You don't have any saved projects yet—try creating one first (for example: 'Create a project called Alpha for customer Acme').
> quit
Goodbye!
""""""""""
