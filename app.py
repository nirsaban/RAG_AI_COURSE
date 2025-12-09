import os
from flask import Flask, request, jsonify, render_template
import boto3
from botocore.exceptions import ClientError
from google import genai


from dotenv import load_dotenv
load_dotenv()

AWS_REGION = os.getenv("AWS_REGION")
BEDROCK_KB_ID = os.getenv("BEDROCK_KB_ID")
BEDROCK_MODEL_ARN = os.getenv("BEDROCK_MODEL_ARN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

required_env = {
    "AWS_REGION": AWS_REGION,
    "BEDROCK_KB_ID": BEDROCK_KB_ID,
    "BEDROCK_MODEL_ARN": BEDROCK_MODEL_ARN,
    "GEMINI_API_KEY": GEMINI_API_KEY,
}

missing = [key for key, val in required_env.items() if not val]
if missing:
    raise RuntimeError(f"Missing required ENV vars: {', '.join(missing)}")


# --------------------------
# Initialize AWS + Gemini
# --------------------------

bedrock_agent = boto3.client(
    "bedrock-agent-runtime",
    region_name=AWS_REGION,
)

# Gemini loads key from env automatically
genai_client = genai.Client(api_key=GEMINI_API_KEY)



# --------------------------
# Helper functions
# --------------------------

def ask_bedrock_kb(user_message: str) -> str:
    """Query Bedrock Knowledge Base"""
    try:
        response = bedrock_agent.retrieve_and_generate(
            input={"text": user_message},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": BEDROCK_KB_ID,
                    "modelArn": BEDROCK_MODEL_ARN,
                },
            },
        )

        output = response.get("output", {})
        answer = output.get("text", "").strip()
        print("Bedrock answer:", answer)
        return answer or "No answer returned from the knowledge base."

    except ClientError as e:
        print("Bedrock client error:", e)
        return "Error querying Bedrock KB."

    except Exception as e:
        print("Unexpected bedrock error:", e)
        return "Unexpected error calling Bedrock KB."


def normalize_with_gemini(user_message: str, kb_answer: str) -> str:
    """Normalize Bedrock KB answer with Gemini"""
    try:
        prompt = f"""
Normalize the following Knowledge Base answer.
Requirements:
- Keep factual information
- Improve clarity and readability
- Do NOT invent any new facts
- Make it conversational and helpful

User message:
{user_message}

KB answer:
{kb_answer}
        """

        response = genai_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )

        final = getattr(response, "text", None)
        return final.strip() if final else kb_answer

    except Exception as e:
        print("Gemini error:", e)
        return kb_answer


# --------------------------
# Flask App
# --------------------------

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    kb_answer = ask_bedrock_kb(user_message)
    final_answer = normalize_with_gemini(user_message, kb_answer)

    return jsonify({
        "user_message": user_message,
        "bedrock_answer": kb_answer,
        "final_answer": final_answer,
    })


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
