from pathlib import Path
import logging

from langchain.agents import create_agent
from langchain.agents.middleware import TodoListMiddleware
from langchain_community.tools import ShellTool
from langchain_core.tools import tool
from langchain.messages import HumanMessage

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

SKILLS_PATH = Path(__file__).parent / "skills"


@tool
def load_skill(skill_name: str) -> str:
    """Load a skill's instructions for specialized tasks (pdf, docx, etc)"""
    logger.info(f"🔧 Tool called: load_skill(skill_name='{skill_name}')")
    skill_path = SKILLS_PATH / skill_name / "SKILL.md"

    if not skill_path.exists():
        available = [d.name for d in SKILLS_PATH.iterdir()
                     if d.is_dir() and (d / "SKILL.md").exists()]
        logger.warning(f"❌ Skill '{skill_name}' not found")
        return f"Skill '{skill_name}' not found. Available: {', '.join(available)}"

    logger.info(f"✅ Loaded skill: {skill_name}")
    return skill_path.read_text(encoding="utf-8")


@tool
def read_skill_file(skill_name: str, filename: str) -> str:
    """Read a reference file from a skill (e.g., forms.md, reference.md, ooxml.md).

    Args:
        skill_name: The skill name (e.g., 'pdf', 'docx')
        filename: The file to read (e.g., 'forms.md', 'reference.md')
    """
    logger.info(
        f"🔧 Tool called: read_skill_file(skill_name='{skill_name}', filename='{filename}')")
    file_path = SKILLS_PATH / skill_name / filename

    if not file_path.exists():
        logger.warning(f"❌ File not found: {file_path}")
        return f"File '{filename}' not found in skill '{skill_name}'"

    logger.info(f"✅ Read file: {skill_name}/{filename}")
    return file_path.read_text(encoding="utf-8")


SYSTEM_PROMPT = """You are a helpful AI assistant with access to specialized skills.

When you encounter tasks involving specific domains or file formats, use the load_skill tool
to gain expert knowledge. Available skills include:
- pdf: PDF manipulation (extract, merge, split, fill forms, etc.)
- docx: Word document creation and editing
- And more (use load_skill to check what's available)

Workflow:
1. Identify if the task needs specialized knowledge
2. Call load_skill(skill_name) to get detailed instructions
3. If the skill mentions reference files (like forms.md), use read_skill_file to read them
4. Follow the instructions from the loaded skill
5. Use available tools as needed

Important:
- Skill scripts are located in: skills/{skill_name}/scripts/
- Example: skills/pdf/scripts/check_fillable_fields.py
- When running skill scripts, use the full path from current directory

Always load relevant skills BEFORE attempting specialized tasks."""


def create_skill_agent():
    """Create the agent instance"""
    shell_tool = ShellTool()
    original_run = shell_tool._run

    def logged_run(*args, **kwargs):
        command = args[0] if args else kwargs.get('commands', 'unknown')
        logger.info(f"🔧 Tool called: ShellTool.run(commands={command!r})")
        result = original_run(*args, **kwargs)
        logger.info(
            f"✅ ShellTool result: {result[:200] if result else 'None'}...")
        return result

    shell_tool._run = logged_run

    return create_agent(
        model="google_vertexai:gemini-2.5-flash",
        tools=[shell_tool, load_skill, read_skill_file],
        middleware=[TodoListMiddleware()],
        system_prompt=SYSTEM_PROMPT
    )


if __name__ == "__main__":
    logger.info("=" * 80)
    logger.info("Running skill agent")
    logger.info("=" * 80)

    agent = create_skill_agent()

    # Edit this query to test different tasks
    # Help me merge two PDF files (minimal-document.pdf and pdflatex-outline) and save to merged.pdf
    query = "Fill Sample-Fillable-PDF.pdf with: name='Alice Johnson', select first choice from dropdown, check options 1 and 3, dependent name='Bob Johnson', age='12'. Save as filled-sample.pdf"

    logger.info(f"📝 Query: {query}")
    result = agent.invoke({"messages": [HumanMessage(query)]})

    logger.info(f"📊 Total messages in result: {len(result['messages'])}")

    if "todos" in result:
        print("\n" + "=" * 80)
        print("📋 TODO LIST:")
        print("=" * 80)
        for todo in result["todos"]:
            status = todo.get("status", "unknown")
            content = todo.get("content", "")
            print(f"  [{status.upper()}] {content}")

    print("\n" + "=" * 80)
    print("💬 AGENT RESPONSE:")
    print("=" * 80)

    ai_response = None
    for msg in reversed(result['messages']):
        if hasattr(msg, 'content') and msg.content and hasattr(msg, 'type') and msg.type == 'ai':
            ai_response = msg.content
            break

    if ai_response:
        print(ai_response)
    else:
        print("Task completed (no text response)")
