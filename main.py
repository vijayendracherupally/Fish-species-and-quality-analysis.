from pipeline import analyze_fish, generate_report

def main(image_path: str, output_report: str):
    """Main function to run the fish analysis pipeline."""
    analysis = analyze_fish(image_path)
    report = generate_report(analysis)
    with open(output_report, 'w') as f:
        f.write(report)
    print(f"Analysis complete. Report saved to {output_report}")

if __name__ == "__main__":
    image_path = "sample_fish_image.jpg"  # Replace with your image path
    output_report = "fish_analysis_report.txt"
    main(image_path, output_report)