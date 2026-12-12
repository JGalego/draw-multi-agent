"""
Multi-Agent System Extractor & Executor.

A Gradio web application that uses a vision model (Hugging Face Inference
Providers or OpenAI) to convert hand-drawn diagrams of multi-agent systems into
structured JSON, then executes them using CrewAI. Runs locally or as a
Hugging Face Space.

Features:
    - Image upload or webcam capture for diagrams
    - AI-powered diagram analysis
    - Configurable shape conventions for diagram interpretation
    - CrewAI-powered agent execution
    - Observability with metrics and logging
    - JSON export/import for system definitions

Usage:
    python app.py

Environment Variables:
    HF_TOKEN: Token for Hugging Face models (ignored on Spaces)
    OPENAI_API_KEY: Key for OpenAI models (ignored on Spaces)
    DEFAULT_PROVIDER: "Hugging Face" or "OpenAI"
    DEFAULT_VISION_MODEL: Extraction model for the default provider
    DEFAULT_EXECUTION_MODEL: Execution model for the default provider

Example:
    >>> from app import extract_system_from_image, execute_system
    >>> system = extract_system_from_image("diagram.png", "ovals=agents", api_key)
    >>> result = execute_system(system, "analyze this", api_key)
"""

# Standard imports
import base64
import json
import os
import logging
import re
import tempfile

from datetime import datetime
from typing import Dict, Any, Optional

# Library imports
import gradio as gr

from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

load_dotenv()

# Spaces are multi-user: never fall back to the owner's keys there
IS_SPACE = bool(os.getenv("SPACE_ID"))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
    + ([] if IS_SPACE else [logging.FileHandler('execution.log')])
)

logger = logging.getLogger(__name__)

HF = "Hugging Face"
OPENAI = "OpenAI"

# The first model in each list is the default
PROVIDERS = {
    HF: {
        "base_url": "https://router.huggingface.co/v1",
        "env_key": "HF_TOKEN",
        "vision_models": [
            "Qwen/Qwen3.8-27B",
            "google/gemma-4-31B-it",
            "zai-org/GLM-5.3-Flash",
            "moonshotai/Kimi-K3",
        ],
        "execution_models": [
            "openai/gpt-oss-120b",
            "zai-org/GLM-5.3",
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "Qwen/Qwen3.8-27B",
        ],
    },
    OPENAI: {
        "base_url": None,
        "env_key": "OPENAI_API_KEY",
        "vision_models": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
        "execution_models": ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
    },
}


def _default_provider() -> str:
    """Pick the provider selected when the app starts."""
    if os.getenv("DEFAULT_PROVIDER") in PROVIDERS:
        return os.environ["DEFAULT_PROVIDER"]
    if not IS_SPACE and os.getenv("OPENAI_API_KEY") and not os.getenv("HF_TOKEN"):
        return OPENAI
    return HF


DEFAULT_PROVIDER = _default_provider()


def model_choices(provider: str, kind: str) -> list[str]:
    """List the models for a provider, default first.

    Args:
        provider: Key in PROVIDERS.
        kind: Either "vision" or "execution".
    """
    models = PROVIDERS[provider][f"{kind}_models"]
    override = os.getenv(f"DEFAULT_{kind.upper()}_MODEL")
    if override and provider == DEFAULT_PROVIDER:
        return [override] + [m for m in models if m != override]
    return list(models)


def resolve_api_key(
    provider: str,
    typed_key: str,
    oauth_token: Optional[str] = None
) -> str:
    """Pick the credential for a request.

    A typed key wins, then the signed-in Hugging Face user's token, then
    (outside Spaces only) the environment.
    """
    if typed_key and typed_key.strip():
        return typed_key.strip()
    if provider == HF and oauth_token:
        return oauth_token
    if not IS_SPACE:
        return os.getenv(PROVIDERS[provider]["env_key"], "")
    return ""


def missing_key_message(provider: str) -> str:
    """Tell the user how to supply a credential."""
    if provider == HF and IS_SPACE:
        return "❌ Please sign in with Hugging Face or paste a token"
    return f"❌ Please provide your {provider} API key"

EXTRACTION_PROMPT_TEMPLATE = """
You are an expert at analyzing hand-drawn diagrams of multi-agent systems
and converting them to structured JSON.

The user has drawn a diagram with the following conventions:
{shape_description}

Please analyze this diagram carefully and extract:
1. All agents in the system
2. Their roles
3. Their tools
4. The tasks each tool performs
5. The expected outputs

Return a JSON object with the following structure:

{{
    "agents": [
        {{
            "name": "Agent Name",
            "role": "Agent Role Description",
            "tools": [
            {{
                "name": "Tool Name",
                "tasks": ["task1", "task2"],
                "description": "What this tool does"
            }}
            ],
            "output": "Expected output description",
            "dependencies": ["other_agent_names"]
        }}
    ],
    "workflow": {{
        "description": "Overall workflow description",
        "steps": ["step1", "step2", "..."]
    }}
}}

Important:
- Extract exact text from the diagram as much as possible
- Infer connections between agents based on arrows/lines
- If text is unclear, make reasonable interpretations
- Ensure all agent names are consistent
- Include dependencies based on visual connections

Please analyze the image and return ONLY the JSON object, no other text.
"""

def image_mime_type(image_path: str) -> str:
    """Detect the MIME type from the file contents (webcam shots aren't JPEG)."""
    with Image.open(image_path) as image:
        return image.get_format_mimetype() or "image/jpeg"

def parse_json_response(content: str) -> dict:
    """Parse the JSON object in a model reply.

    Ignores code fences, surrounding chatter and <think> blocks.
    """
    content = content.split("</think>")[-1]
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end < start:
        raise json.JSONDecodeError("No JSON object found", content, 0)
    return json.loads(content[start:end + 1])

def encode_image(image_path: str) -> str:
    """Encode image to base64 string.

    Args:
        image_path: Path to the image file to encode.

    Returns:
        Base64 encoded string of the image content.

    Raises:
        FileNotFoundError: If the image file does not exist.
        IOError: If the file cannot be read.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def extract_system_from_image(
    image_file_path: str,
    shape_desc: str,
    api_key: str,
    model: Optional[str] = None,
    provider: str = DEFAULT_PROVIDER
) -> dict:
    """
    Extract multi-agent system structure from image using a vision model

    Args:
        image_file_path: Path to the hand-drawn diagram image
        shape_desc: User's description of what shapes represent
        api_key: API key or token for the provider
        model: Vision model to use (default: the provider's first choice)
        provider: Key in PROVIDERS

    Returns:
        Dictionary containing extracted system structure
    """
    model = model or model_choices(provider, "vision")[0]

    # Hugging Face's router speaks the OpenAI API
    client = OpenAI(api_key=api_key, base_url=PROVIDERS[provider]["base_url"])

    # Encode image
    base64_image = encode_image(image_file_path)

    # Create prompt
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(shape_description=shape_desc)

    # Call the vision model
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image_mime_type(image_file_path)};base64,{base64_image}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            # Leaves room for models that reason before answering
            max_tokens=8192,
            temperature=0.2
        )

        # Extract JSON from response
        content = response.choices[0].message.content or ""

        result = parse_json_response(content)

        # Add metadata
        result["_metadata"] = {
            "provider": provider,
            "model": model,
            "extraction_timestamp": None,  # Can add timestamp if needed
            "shape_conventions": shape_desc
        }

        return result

    except json.JSONDecodeError as e:
        raise ValueError(
            f"Failed to parse JSON from model response: {e}"
        ) from e
    except Exception as e:
        raise RuntimeError(f"Error during extraction: {str(e)}") from e

def validate_system_json(system_json: dict) -> tuple[bool, str]:  # pylint: disable=too-many-return-statements
    """
    Validate the extracted system JSON structure.

    Performs comprehensive validation of the multi-agent system structure,
    including agents, tools, and workflow definitions.

    Args:
        system_json: Dictionary containing the extracted system structure.

    Returns:
        A tuple of (is_valid, message) where is_valid is True if the
        structure is valid, and message contains either "Valid" or an
        error description.
    """
    if not isinstance(system_json, dict):
        return False, "System JSON must be a dictionary"

    if "agents" not in system_json:
        return False, "Missing 'agents' key in system JSON"

    if not isinstance(system_json["agents"], list):
        return False, "'agents' must be a list"

    if len(system_json["agents"]) == 0:
        return False, "'agents' list cannot be empty"

    agent_names = set()
    for i, agent in enumerate(system_json["agents"]):
        if "name" not in agent:
            return False, f"Agent {i} missing 'name' field"
        if "role" not in agent:
            return False, f"Agent {i} ({agent.get('name', 'unknown')}) missing 'role' field"

        # Track agent names for dependency validation
        agent_names.add(agent.get("name"))

        # Validate tools structure if present
        if "tools" in agent and not isinstance(agent["tools"], list):
            return False, f"Agent '{agent['name']}' tools must be a list"

    # Validate dependencies reference existing agents
    for agent in system_json["agents"]:
        dependencies = agent.get("dependencies", [])
        for dep in dependencies:
            if dep not in agent_names:
                return False, f"Agent '{agent['name']}' has unknown dependency: '{dep}'"

    return True, "Valid"


def execute_system(
    system_json_data: Dict[str, Any],
    query_text: str,
    api_key: str,
    provider: str = DEFAULT_PROVIDER,
    model: Optional[str] = None
) -> str:
    # pylint: disable=too-many-locals
    """
    Execute a multi-agent system using CrewAI

    Args:
        system_json_data: Extracted system structure
        query_text: User query to execute
        api_key: API key or token for the provider
        provider: Key in PROVIDERS
        model: Execution model (default: the provider's first choice)

    Returns:
        Execution result as string
    """
    # pylint: disable=import-outside-toplevel
    from crewai import Agent, Task, Crew, Process, LLM

    model = model or model_choices(provider, "execution")[0]
    logger.info("Starting execution with CrewAI (%s, %s)", provider, model)

    # The key is passed to the client, not os.environ, which all users share.
    # provider="openai" selects the client and keeps IDs like "openai/gpt-oss-120b".
    llm = LLM(
        model=model,
        provider="openai",
        base_url=PROVIDERS[provider]["base_url"],
        api_key=api_key,
        temperature=0.7
    )

    # Create agents from JSON
    agents = []
    tasks = []

    for agent_config in system_json_data.get("agents", []):
        # Create agent
        agent = Agent(
            role=agent_config.get("role", "Assistant"),
            goal=f"Execute tasks related to: {agent_config.get('name', 'Unknown')}",
            backstory=f"An AI agent specialized in {agent_config.get('role', 'assistance')}",
            verbose=True,
            allow_delegation=True,
            llm=llm
        )
        agents.append(agent)

        # Create tasks for this agent
        tools_info = agent_config.get("tools", [])
        for tool in tools_info:
            task_description = f"{tool.get('description', tool.get('name', 'Task'))}"
            if tool.get('tasks'):
                task_description += f"\nSubtasks: {', '.join(tool.get('tasks', []))}"

            task = Task(
                description=task_description,
                agent=agent,
                expected_output=agent_config.get("output", "Completed task result")
            )
            tasks.append(task)

    # If no specific tasks, create a general task
    if not tasks and agents:
        task = Task(
            description=query_text,
            agent=agents[0],
            expected_output="Response to the user query"
        )
        tasks.append(task)

    # Create and run crew
    crew = Crew(
        agents=agents,
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        tracing=False
    )

    logger.info("Running CrewAI crew...")
    return str(crew.kickoff())


def generate_script(
    system_json_data: Dict[str, Any],
    query_text: str,
    provider: str = DEFAULT_PROVIDER,
    model: Optional[str] = None
) -> str:  # pylint: disable=too-many-locals
    """
    Generate a standalone Python script to run the multi-agent system with CrewAI.

    Diagram text is untrusted, so every value is written with repr().

    Args:
        system_json_data: Extracted system structure
        query_text: User query to execute
        provider: Key in PROVIDERS
        model: Execution model (default: the provider's first choice)

    Returns:
        Python script as a string
    """
    model = model or model_choices(provider, "execution")[0]
    env_key = PROVIDERS[provider]["env_key"]
    base_url = PROVIDERS[provider]["base_url"]

    agents_code = []
    tasks_code = []
    agent_names = []
    task_names = []

    for i, agent_config in enumerate(system_json_data.get("agents", [])):
        name = str(agent_config.get("name", f"Agent{i}"))
        agent_name = f"agent_{i}_" + re.sub(r"\W", "_", name.lower())
        agent_names.append(agent_name)
        role = str(agent_config.get("role", "Assistant"))
        output = str(agent_config.get("output", "Completed task result"))

        # Generate agent code
        agents_code.append(f'''
{agent_name} = Agent(
    role={role!r},
    goal={f"Execute tasks related to: {name}"!r},
    backstory={f"An AI agent specialized in {role.lower()}"!r},
    verbose=True,
    allow_delegation=True,
    llm=llm
)''')

        # Generate tasks from tools
        for j, tool in enumerate(agent_config.get("tools", [])):
            task_name = f"{agent_name}_task_{j}"
            task_names.append(task_name)
            task_description = str(tool.get("description", tool.get("name", "Task")))
            subtasks = tool.get("tasks", [])
            if subtasks:
                task_description += f"\nSubtasks: {', '.join(subtasks)}"

            tasks_code.append(f'''
{task_name} = Task(
    description={task_description!r},
    agent={agent_name},
    expected_output={output!r}
)''')

    # If no tasks, create a default task
    if not task_names and agent_names:
        tasks_code.append(f'''
# Default task (no specific tasks defined in the system)
default_task = Task(
    description={query_text!r},
    agent={agent_names[0]},
    expected_output="Response to the user query"
)''')
        task_names = ["default_task"]

    agents_block = "\n".join(agents_code)
    tasks_block = "\n".join(tasks_code)
    agents_list = ",\n        ".join(agent_names)
    tasks_list = ",\n        ".join(task_names)

    script = f'''#!/usr/bin/env python3
"""
CrewAI Multi-Agent System

Generated from extracted system JSON.
Run with: python crewai_system.py
"""

import os

from crewai import Agent, Task, Crew, Process, LLM

# Ensure API key is set
if not os.getenv("{env_key}"):
    raise ValueError("Please set {env_key} environment variable")

# Initialize LLM
llm = LLM(
    model={model!r},
    provider="openai",
    base_url={base_url!r},
    api_key=os.environ["{env_key}"],
    temperature=0.7
)

# =============================================================================
# AGENTS
# =============================================================================
{agents_block}

# =============================================================================
# TASKS
# =============================================================================
{tasks_block}

# =============================================================================
# CREW
# =============================================================================

crew = Crew(
    agents=[
        {agents_list}
    ],
    tasks=[
        {tasks_list}
    ],
    process=Process.sequential,
    verbose=True
)

# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":
    result = crew.kickoff()
    print(result)
'''

    return script


def save_download(filename: str, content: str) -> str:
    """Write a download to its own directory, so users never share files."""
    path = os.path.join(tempfile.mkdtemp(), filename)
    with open(path, "w", encoding='utf-8') as f:
        f.write(content)
    return path


# Default example prompt
DEFAULT_PROMPT = """In my image:
- Ovals represent agents
- Squares inside the ovals represent the roles of the agents
- Rounded squares represent the tools of the agents
- Circles represent the tasks of the tools
- Diamond shapes represent the output of the agents"""

# Example prompts for reference
EXAMPLE_PROMPTS = {
    "Standard Convention": DEFAULT_PROMPT,
    "Alternative 1": """In my diagram:
- Rectangles are agents
- Circles inside rectangles are their roles
- Hexagons are tools
- Ovals are tasks
- Triangles are outputs""",
    "Alternative 2": """My conventions:
- Large boxes = agents
- Small boxes = roles
- Rounded boxes = tools
- Dots = tasks
- Stars = outputs"""
}

def extract_tab(session):
    """Create the Extract System tab"""
    with gr.Column():
        gr.Markdown("## 📸 Step 1: Upload Diagram")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="Upload hand-drawn diagram",
                    type="filepath",
                    sources=["upload", "webcam"],
                    webcam_options=gr.WebcamOptions(
                        mirror=False,
                    )
                )
                gr.Markdown("**Supported:** `PNG`, `JPG`, `JPEG` (Max 200MB)")

            with gr.Column(scale=1):
                gr.Markdown("## ✏️ Step 2: Describe Shapes")

                with gr.Accordion("📋 View Example Prompts", open=False):
                    for name, prompt in EXAMPLE_PROMPTS.items():
                        gr.Markdown(f"**{name}:**\n```\n{prompt}\n```")

                shape_desc = gr.Textbox(
                    label="Describe your shape conventions",
                    value=DEFAULT_PROMPT,
                    lines=8,
                    placeholder="Tell us what each shape represents..."
                )

                gr.Markdown("✅ Prompt provided", elem_classes=["success-message"])

        gr.Markdown("## 🤖 Step 3: Extract System")

        model_choice = gr.Dropdown(
            choices=model_choices(DEFAULT_PROVIDER, "vision"),
            value=model_choices(DEFAULT_PROVIDER, "vision")[0],
            label="Vision model",
            allow_custom_value=True
        )

        extract_button = gr.Button("🔍 Extract", variant="primary", size="lg")

        with gr.Row():
            extraction_status = gr.Textbox(label="Status", lines=2, interactive=False)

        with gr.Row():
            json_output = gr.JSON(label="Extracted System JSON")
            json_download = gr.File(label="Download JSON")

    # Handle extraction
    def handle_extraction(image, description, provider, typed_key, oauth_token, model):
        if not image:
            return "❌ Please upload an image", None, None
        if not description.strip():
            return "❌ Please provide shape descriptions", None, None
        api_key = resolve_api_key(provider, typed_key, oauth_token)
        if not api_key:
            return missing_key_message(provider), None, None

        try:
            result = extract_system_from_image(
                image, description, api_key, model, provider
            )
            json_path = save_download(
                "extracted_system.json", json.dumps(result, indent=2)
            )

            return (
                "✅ System extracted successfully!",
                result,
                json_path
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            return f"❌ Error: {str(e)}", None, None

    extract_button.click(  # pylint: disable=no-member
        fn=handle_extraction,
        inputs=[
            image_input, shape_desc, session["provider"], session["api_key"],
            session["oauth_token"], model_choice
        ],
        outputs=[extraction_status, json_output, json_download]
    )

    return {
        "json_output": json_output,
        "model": model_choice
    }


def execute_tab(shared_state, session):
    """Create the Execute Agents tab"""
    with gr.Column():
        gr.Markdown("## 📝 Step 4: Run Query")

        with gr.Row():
            with gr.Column():
                json_input = gr.JSON(label="System JSON (from Extract tab)")
                upload_json = gr.File(label="Or upload JSON file", file_types=[".json"])

            with gr.Column():
                query_input = gr.Textbox(
                    label="Enter your query",
                    placeholder="What would you like the agents to do?",
                    lines=4
                )

                model_choice = gr.Dropdown(
                    choices=model_choices(DEFAULT_PROVIDER, "execution"),
                    value=model_choices(DEFAULT_PROVIDER, "execution")[0],
                    label="Execution model",
                    allow_custom_value=True
                )

        execute_button = gr.Button("🚀 Run", variant="primary", size="lg")
        generate_script_btn = gr.Button("📄 Generate Script", variant="secondary", size="lg")

        with gr.Row():
            execution_status = gr.Textbox(label="Execution Status", lines=3, interactive=False)

        with gr.Row():
            execution_output = gr.Textbox(label="Results", lines=15, interactive=False)

        with gr.Row():
            script_output = gr.Code(
                label="Generated CrewAI Script",
                language="python",
                lines=20,
                interactive=False,
                visible=False
            )
            script_download = gr.File(label="Download Script", visible=False)

    # Handle JSON file upload
    def load_json_file(file):
        if file:
            with open(file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None

    upload_json.change(  # pylint: disable=no-member
        fn=load_json_file,
        inputs=[upload_json],
        outputs=[json_input]
    )

    # Handle execution
    def handle_execution(json_data, query, provider, typed_key, oauth_token, model, history):
        if not json_data:
            return "❌ Please provide system JSON", "", history
        if not query.strip():
            return "❌ Please enter a query", "", history
        api_key = resolve_api_key(provider, typed_key, oauth_token)
        if not api_key:
            return missing_key_message(provider), "", history

        start = datetime.now()

        def record(message):
            history["logs"].append(f"{datetime.now():%Y-%m-%d %H:%M:%S} - {message}")

        record(f"Query: {query}")
        record(f"Running with {provider} / {model}")
        metrics = {
            "framework": "CrewAI",
            "provider": provider,
            "model": model,
            "timestamp": start.isoformat(),
            "query": query,
            "num_agents": len(json_data.get("agents", [])),
        }

        try:
            result = execute_system(json_data, query, api_key, provider, model)
            status = "✅ Execution completed!"
            metrics["success"] = True
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Execution failed: %s", e, exc_info=True)
            result, status = "", f"❌ Error: {str(e)}"
            metrics.update(success=False, error=str(e))

        metrics["duration_seconds"] = (datetime.now() - start).total_seconds()
        record(f"{status} ({metrics['duration_seconds']:.2f}s)")
        history["metrics"] = metrics
        return status, result, history

    execute_button.click(  # pylint: disable=no-member
        fn=handle_execution,
        inputs=[
            json_input, query_input, session["provider"], session["api_key"],
            session["oauth_token"], model_choice, session["history"]
        ],
        outputs=[execution_status, execution_output, session["history"]]
    )

    # Handle script generation
    def handle_generate_script(json_data, query, provider, model):
        if not json_data:
            return (
                gr.update(visible=True, value="# Error: Please provide system JSON first"),
                gr.update(visible=False)
            )

        try:
            script = generate_script(
                json_data, query or "Execute the multi-agent workflow", provider, model
            )
            script_path = save_download("crewai_system.py", script)

            return (
                gr.update(visible=True, value=script),
                gr.update(visible=True, value=script_path)
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            return (
                gr.update(visible=True, value=f"# Error generating script: {str(e)}"),
                gr.update(visible=False)
            )

    generate_script_btn.click(  # pylint: disable=no-member
        fn=handle_generate_script,
        inputs=[json_input, query_input, session["provider"], model_choice],
        outputs=[script_output, script_download]
    )

    # Sync JSON from extract tab
    if "json_output" in shared_state:
        shared_state["json_output"].change(  # pylint: disable=no-member
            fn=lambda x: x,
            inputs=[shared_state["json_output"]],
            outputs=[json_input]
        )

    return {"model": model_choice}

def analyze_results_tab(session):
    """Create the Analyze Results tab"""
    with gr.Column():
        gr.Markdown("## 📊 Step 5: Analyze Results")

        with gr.Row():
            refresh_button = gr.Button("🔄 Refresh", variant="secondary")
            show_last_n = gr.Slider(
                minimum=10,
                maximum=200,
                value=50,
                step=10,
                label="Show last N log lines"
            )
            newest_first = gr.Checkbox(label="Newest first", value=True)

        with gr.Row():
            with gr.Column():
                metrics_display = gr.JSON(label="System Metrics")

            with gr.Column():
                logs_display = gr.Code(
                    label="Execution Logs",
                    language=None,
                    lines=20,
                    interactive=False
                )

        download_logs = gr.Button("💾 Download")
        logs_file = gr.File(label="Log File")

        def refresh_metrics(history, last_n, reverse):
            metrics = history["metrics"] or {"status": "No execution data yet"}
            lines = history["logs"][-int(last_n):]
            if reverse:
                lines = lines[::-1]
            return metrics, "\n".join(lines) or "No logs available yet!"

        def save_logs(history):
            if not history["logs"]:
                return None
            return save_download("execution.log", "\n".join(history["logs"]) + "\n")

        refresh_button.click(  # pylint: disable=no-member
            fn=refresh_metrics,
            inputs=[session["history"], show_last_n, newest_first],
            outputs=[metrics_display, logs_display]
        )

        download_logs.click(  # pylint: disable=no-member
            fn=save_logs,
            inputs=[session["history"]],
            outputs=[logs_file]
        )

def create_app():
    """Create and configure the Gradio application"""
    with gr.Blocks(
        title="Diagram-to-Agents",
    ) as app:
        gr.Markdown("""
        # 🤖 Diagram-to-Agents
        ### Convert hand-drawn diagrams of multi-agent systems to JSON → Execute with CrewAI
        """)

        with gr.Row():
            provider = gr.Radio(
                choices=list(PROVIDERS),
                value=DEFAULT_PROVIDER,
                label="Model provider"
            )
            api_key = gr.Textbox(
                label="API key / token",
                type="password",
                placeholder="hf_... or sk-...",
                info=(
                    "Optional if signed in with Hugging Face" if IS_SPACE
                    else "Leave empty to use HF_TOKEN / OPENAI_API_KEY"
                )
            )

        # Per-session state, kept on the server
        session = {
            "provider": provider,
            "api_key": api_key,
            "oauth_token": gr.State(None),
            "history": gr.State({"metrics": None, "logs": []}),
        }

        # OAuth only works on Spaces; locally it would require an HF login to start
        if IS_SPACE:
            gr.LoginButton()

            def load_token(oauth_token: gr.OAuthToken | None):
                return oauth_token.token if oauth_token else None

            app.load(  # pylint: disable=no-member
                fn=load_token,
                outputs=[session["oauth_token"]]
            )

        with gr.Tabs():
            with gr.Tab("🎨 Extract System"):
                shared_state = extract_tab(session)

            with gr.Tab("🚀 Execute Agents"):
                execution_state = execute_tab(shared_state, session)

            with gr.Tab("📊 Analyze Results"):
                analyze_results_tab(session)

        # Switching provider clears the key, so it is never sent to the other one
        def switch_provider(name):
            vision = model_choices(name, "vision")
            execution = model_choices(name, "execution")
            return (
                gr.update(value=""),
                gr.update(choices=vision, value=vision[0]),
                gr.update(choices=execution, value=execution[0])
            )

        provider.change(  # pylint: disable=no-member
            fn=switch_provider,
            inputs=[provider],
            outputs=[api_key, shared_state["model"], execution_state["model"]]
        )

    return app


def main():
    """Main entrypoint"""
    app = create_app()
    app.launch(
        theme=gr.themes.Soft(),
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False
    )

if __name__ == "__main__":
    main()
