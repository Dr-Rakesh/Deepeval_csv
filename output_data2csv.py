import os
import fitz  # PyMuPDF
import pandas as pd
import re

# Function to extract text from a PDF file
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page_num in range(doc.page_count):
        page = doc.load_page(page_num)
        text += page.get_text("text")
    return text

# Function to extract relevant data from the text (excluding "User Question")
def extract_data_from_text(text):
    # Define regex patterns for each field
    input_question_pattern = r"Input Question:\s*(.*)"
    llm_answer_pattern = r"LLM Answer:\s*(.*(?:\n.*)*)\nExpected Answer"
    expected_answer_pattern = r"Expected Answer:\s*(.*(?:\n.*)*)\nRetrieval Context"
    context_pattern = r"Retrieval Context:\s*((?:.|\n)*?)\nMetric Score"  # Improved pattern for multi-line contexts
    
    # Extract input question, LLM answer, expected answer, and context
    input_question_match = re.search(input_question_pattern, text)
    llm_answer_match = re.search(llm_answer_pattern, text)
    expected_answer_match = re.search(expected_answer_pattern, text)
    context_match = re.search(context_pattern, text)

    input_question = input_question_match.group(1) if input_question_match else ""
    llm_answer = llm_answer_match.group(1).replace('\n', ' ').strip() if llm_answer_match else ""
    expected_answer = expected_answer_match.group(1).replace('\n', ' ').strip() if expected_answer_match else ""
    
    # Updated context extraction: handles multi-line context correctly
    context = context_match.group(1).replace('\n', ' ').strip() if context_match else ""

    # Extract the metric scores
    metrics_pattern = {
        'contextual_precision': r"contextual_precision\s+([\d.]+)",
        'contextual_recall': r"contextual_recall\s+([\d.]+)",
        'contextual_relevancy': r"contextual_relevancy\s+([\d.]+)",
        'answer_relevancy': r"answer_relevancy\s+([\d.]+)",
        'faithfulness': r"faithfulness\s+([\d.]+)",
        'hallucination': r"hallucination\s+([\d.]+)",
        'bias': r"bias\s+([\d.]+)",
        'toxicity': r"toxicity\s+([\d.]+)",
        'g_eval': r"g_eval\s+([\d.]+)",
        'summarization': r"summarization\s+([\d.]+)",
        'perplexity_score': r"perplexity_score\s+([\d.]+)",
        'bleu_score': r"bleu_score\s+([\d.]+)",
        'rouge1_score': r"rouge1_score\s+([\d.]+)",
        'rouge2_score': r"rouge2_score\s+([\d.]+)",
        'rougeL_score': r"rougeL_score\s+([\d.]+)",
        'meteor_score': r"meteor_score\s+([\d.]+)"
    }

    metrics = {}
    for key, pattern in metrics_pattern.items():
        match = re.search(pattern, text)
        metrics[key] = match.group(1) if match else ""

    return {
        'input_question': input_question,
        'llm_answer': llm_answer,
        'expected_answer': expected_answer,
        'contexts': context,
        **metrics
    }

# Function to process all PDF files in the input folder and compile data into CSV
def process_pdfs_to_csv(input_folder, output_csv):
    data_rows = []

    # Iterate over all PDF files in the input folder
    for pdf_file in os.listdir(input_folder):
        if pdf_file.endswith(".pdf"):
            pdf_path = os.path.join(input_folder, pdf_file)
            print(f"Processing {pdf_path}...")

            # Extract text from the current PDF file
            text = extract_text_from_pdf(pdf_path)
            
            # Extract relevant data fields from the text
            data = extract_data_from_text(text)
            data_rows.append(data)

    # Convert the extracted data into a pandas DataFrame
    df = pd.DataFrame(data_rows)

    # Save the DataFrame to a CSV file
    df.to_csv(output_csv, index=False)
    print(f"Data saved to {output_csv}")


# Main function to execute the processing
if __name__ == "__main__":
    input_folder = r"C:\Users\z004zn2u\Downloads\evaluation_reports (13)"  # Folder containing PDF files
    output_csv = "output_data.csv"  # Output CSV file
    process_pdfs_to_csv(input_folder, output_csv)
