import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="CV Parser", page_icon="📄", layout="wide")

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 50% 0%, #1a2550 0%, #0B1020 55%);
}
.hero {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 24px;
}
.hero .tag {
    font-size: 12px;
    letter-spacing: 2px;
    color: #8da2ff;
    text-transform: uppercase;
}
.hero h1 { margin: 6px 0 4px 0; font-size: 40px; }
.hero p { color: #9aa6c7; margin: 0; }

[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,0.04);
    border: 2px dashed rgba(141,162,255,0.45);
    border-radius: 14px;
    padding: 24px;
}

.stButton > button {
    background: linear-gradient(90deg, #6C8CFF, #9B6CFF);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 0.6rem 1.6rem;
    font-weight: 600;
}
.stButton > button:hover { filter: brightness(1.15); color: white; }

[data-testid="stJson"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 16px;
}
</style>
""", unsafe_allow_html=True)

model_name = "Qwen/Qwen2.5-3B-Instruct"


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return tokenizer, model


tokenizer, model = load_model()

def generate_text(prompt, max_length=2000, num_return_sequences=1):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        num_return_sequences=num_return_sequences,
        do_sample=False,
    )
    return [tokenizer.decode(output, skip_special_tokens=True) for output in outputs][0]


name_schema = ResponseSchema(
    name="full_name",
    description="The full name of the candidate."
)
email_schema = ResponseSchema(
    name="email",
    description="The email of the candidate."
)
education_schema = ResponseSchema(
    name="education",
    description="A list of objects with degree (the degree or major only, without the study year), institution and year (the graduation year as an integer, or null if not stated).",
    type="list"
)
skills_schema = ResponseSchema(
    name="skills",
    description="A list of the candidate's skills.",
    type="list"
)
experience_schema = ResponseSchema(
    name="experience",
    description="A list of objects with role, company and years. Only jobs and internships, not projects or courses. Empty list if none.",
    type="list"
)
response_schemas = [name_schema, email_schema, education_schema, skills_schema, experience_schema]
output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
format_instructions = output_parser.get_format_instructions()

profile_extraction_template = """
You are a smart HR assistant that extracts a candidate profile from a CV.

Extract the full_name, email, education, skills, and experience of the candidate.

Strict rules for "experience":
- Include ONLY real jobs or formal internships at a company/organization.
- NEVER include university courses or subjects (such as Data Mining), academic or personal projects, competitive programming (such as Codeforces), or student roles.
- If there are no real jobs or internships, "experience" MUST be an empty list: [].

Respond ONLY in JSON format as follows:
{format_instructions}

Example Output:
{{
  "full_name": "John Smith",
  "email": "john.smith@email.com",
  "education": [{{"degree": "B.Sc. Computer Science", "institution": "MIT", "year": 2020}}],
  "skills": ["Python", "Machine Learning", "Data Analysis"],
  "experience": []
}}

The example is only to show the format, do not copy its data.

Now extract from the following input:
"{user_input}"
"""


def extract_json_block(text):
    answer = text.split("Now extract from the following input:")[-1]
    block = answer.split("```json")[1].split("```")[0].strip()

    return f"```json\n{block}\n```"

st.markdown("""
<div class="hero">
  <div class="tag">✦ CV Parser</div>
  <h1>Upload a CV. Get structured data.</h1>
  <p>Extract name, education, skills and experience as clean JSON.</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload CV", type="pdf")

if uploaded_file is not None:
    if st.button("Extract"):
        with open("temp_cv.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())

        loader = PyPDFLoader("temp_cv.pdf")
        documents = loader.load()
        user_input = "\n\n".join([doc.page_content for doc in documents])

        prompt = PromptTemplate(
            template=profile_extraction_template,
            input_variables=["user_input", "format_instructions"]
        ).format(user_input=user_input, format_instructions=format_instructions)

        with st.spinner("Extracting..."):
            response = generate_text(prompt, max_length=2000)

        try:
            json_text = extract_json_block(response)
            output_data = output_parser.parse(json_text)
            st.subheader("Result")
            st.markdown(f"**Name:** {output_data['full_name']}")
            st.markdown(f"**Email:** {output_data['email']}")

            st.markdown("**Education**")
            for edu in output_data["education"]:
                st.write(f"- {edu['degree']}, {edu['institution']} ({edu['year']})")

            st.markdown("**Skills**")
            st.write(", ".join(output_data["skills"]))

            st.markdown("**Experience**")
            if output_data["experience"]:
                for exp in output_data["experience"]:
                    st.write(f"- {exp['role']} at {exp['company']} ({exp['years']})")
            else:
                st.write("No experience listed.")
        except Exception as e:
            st.error(f"Could not parse the model output: {e}")
            st.text(response)