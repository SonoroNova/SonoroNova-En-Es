import os
import glob
import pandas as pd
import argparse

def compute_matrix(results_dir, output_file="final_metrics_matrix.csv"):
    """
    Reads utterance-level evaluation CSVs and computes the mean metrics for each TTT+TTS cascade.
    Expected filename format: eval_results_{TTS}_output_{TTT}.csv
    """
    # Columns we want to average
    target_metrics = [
        'BLASER_TTS_Score', 
        'BLASER_TTT_Score', 
        'DNSMOS_OVRL', 
        'TTS_WER', 
        'TTS_CER', 
        'TTT_COMETKiwi_Score'
    ]
    
    # Grab all CSVs in the results directory
    csv_files = glob.glob(os.path.join(results_dir, "*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {results_dir}. Please check the path.")
        return

    summary_data = []

    print(f"Processing {len(csv_files)} evaluation files...\n")

    for file_path in csv_files:
        filename = os.path.basename(file_path)
        
        # Extract TTS and TTT model names from the filename
        # Assumes format: eval_results_Piper_output_towerInstruct-7B.csv
        try:
            name_parts = filename.replace("eval_results_", "").replace(".csv", "").split("_output_")
            if len(name_parts) == 2:
                tts_engine, ttt_model = name_parts[0], name_parts[1]
            else:
                # Fallback for baseline files (e.g., eval_results_seamless.csv)
                tts_engine = "End-to-End Baseline"
                ttt_model = name_parts[0]
        except Exception as e:
            tts_engine, ttt_model = "Unknown", filename

        # Read the CSV
        df = pd.read_csv(file_path)
        
        # Calculate the mean for available metrics
        row_data = {
            "TTT_Model": ttt_model,
            "TTS_Engine": tts_engine,
            "Utterance_Count": len(df)
        }
        
        for metric in target_metrics:
            if metric in df.columns:
                numeric_col = pd.to_numeric(df[metric], errors='coerce')
                # Round to 3 decimal places for clean paper formatting
                row_data[metric] = round(numeric_col.mean(), 3)
            else:
                row_data[metric] = None
                
        summary_data.append(row_data)

    # Convert to DataFrame for clean formatting and export
    summary_df = pd.DataFrame(summary_data)
    
    # Sort the table logically (Baselines first, then by TTT, then TTS)
    summary_df = summary_df.sort_values(by=["TTT_Model", "TTS_Engine"])
    
    # Print the table to the terminal
    print("-" * 110)
    print(summary_df.to_string(index=False))
    print("-" * 110)
    
    # Save to a final CSV
    summary_df.to_csv(output_file, index=False)
    print(f"\nFinal matrix successfully saved to: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute final evaluation matrix for NeurIPS paper.")
    parser.add_argument("--results_dir", type=str, default="./results", help="Directory containing the evaluation CSVs")
    parser.add_argument("--output", type=str, default="final_metrics_matrix.csv", help="Output filename for the aggregated matrix")
    
    args = parser.parse_args()
    compute_matrix(args.results_dir, args.output)