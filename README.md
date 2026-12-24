# CV Parser

An AI-powered CV Parser built with **Python**, **Streamlit**, **Hugging Face Transformers**, and **LangChain**.

The application accepts a CV in PDF format, extracts its text, and uses the `Qwen/Qwen2.5-3B-Instruct` language model to extract candidate information. LangChain's `StructuredOutputParser` parses the model response into structured fields, which are displayed in the Streamlit interface.

## Features

- Upload a CV in PDF format.
- Extract PDF text using `PyPDFLoader`.
- Use `Qwen/Qwen2.5-3B-Instruct` for AI-powered information extraction.
- Parse the model response using LangChain `ResponseSchema` and `StructuredOutputParser`.
- Display extracted candidate information:
  - Full name
  - Email
  - Education
  - Skills
  - Work experience

## Technologies Used

- Python
- Streamlit
- PyTorch
- Hugging Face Transformers
- LangChain
- PyPDF
- pyngrok (for exposing the Streamlit app during the Kaggle demonstration)

## Project Structure

```text
lab3-cv-parser/
├── .streamlit/
├── app.py
├── requirements.txt
├── README.md
└── output/
    └── cv-parser.pdf
```

The `output/cv-parser.pdf` file contains a captured example of the Streamlit interface and an extraction result.

## Execution Environment

The project was cloned and run in a **Kaggle Notebook**. Streamlit was launched inside the Kaggle session, and `pyngrok` was used to expose the local Streamlit port (`8501`) through a public tunnel for the demonstration.

The ngrok URL is temporary. It is available only while the Kaggle session and tunnel are running; it is not a permanent hosted application link.

## How the Application Works

1. The user uploads a CV in PDF format through the Streamlit interface.
2. `PyPDFLoader` extracts the document text.
3. The extracted text is passed to the language model in a prompt.
4. `Qwen/Qwen2.5-3B-Instruct` generates the candidate information.
5. LangChain's `StructuredOutputParser` parses the response according to the defined response schemas.
6. Streamlit displays the extracted name, email, education, skills, and experience.

## Running in Kaggle

The original demonstration workflow was:

1. Open a Kaggle Notebook with Internet enabled and suitable accelerator/runtime resources.
2. Clone this repository:

   ```bash
   !git clone https://github.com/adham10-mount/lab3-cv-parser.git
   ```

3. Change to the project directory:

   ```python
   %cd lab3-cv-parser
   ```

4. Install the project dependencies:

   ```bash
   !pip install -q -r requirements.txt
   ```

5. Configure an ngrok authentication token securely (do not commit the token to GitHub), then start the Streamlit app and expose port `8501` using `pyngrok`.

   The Streamlit process is launched with:

   ```python
   subprocess.Popen([
       "streamlit", "run", "app.py",
       "--server.port", "8501",
       "--server.headless", "true"
   ])
   ```

   Connect the tunnel to port `8501` with `pyngrok`, then open the generated public URL.

**Dependency note:** During the recorded Kaggle setup, pip displayed dependency-conflict warnings involving `huggingface-hub`, `gradio`, and `gradio-client`. The Streamlit server nevertheless started in that session. Dependency versions may need adjustment if reproducing the environment later.

## Model and Runtime Notes

The application uses `Qwen/Qwen2.5-3B-Instruct` through Hugging Face Transformers. Model files are downloaded when the model is loaded, so an internet connection is needed. The model is loaded with `torch.float16` and `device_map="auto"`; sufficient memory and a compatible PyTorch/Transformers environment are required.

## Output Example

See [`output/cv-parser.pdf`](output/cv-parser.pdf) for the captured application interface and example extraction result.
