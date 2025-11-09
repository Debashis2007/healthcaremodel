"""
Script to create a sample healthcare dataset for fine-tuning.
This is a helper script to generate example data in the correct format.
"""

import json
import os

def create_sample_dataset(output_path: str = "data/sample_healthcare.jsonl"):
    """Create a sample healthcare dataset in JSONL format."""
    
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    sample_data = [
        {
            "text": "Patient presents with acute chest pain radiating to the left arm. ECG shows ST elevation in leads II, III, and aVF. Diagnosis: ST-elevation myocardial infarction (STEMI). Treatment: Immediate PCI recommended."
        },
        {
            "text": "Medical history: Type 2 diabetes mellitus, hypertension, hyperlipidemia. Current medications: Metformin 500mg twice daily, Lisinopril 10mg daily, Atorvastatin 20mg daily. Patient is compliant with medications."
        },
        {
            "text": "Laboratory results: Hemoglobin 14.2 g/dL (normal range: 12-16), White blood cell count 8.5 x 10^9/L (normal: 4-11), Platelets 250,000/μL (normal: 150-450k). All values within normal limits."
        },
        {
            "text": "Physical examination: Blood pressure 120/80 mmHg, heart rate 72 beats per minute, respiratory rate 16 per minute, temperature 98.6°F (37°C). Patient appears well, no acute distress."
        },
        {
            "text": "Treatment plan: Start statin therapy for primary prevention, implement lifestyle modifications including diet and exercise, schedule follow-up appointment in 3 months to monitor progress."
        },
        {
            "text": "Patient complaint: Persistent cough for 3 weeks, productive of yellow sputum. Associated symptoms include fever, chills, and shortness of breath. Physical exam reveals decreased breath sounds in right lower lobe."
        },
        {
            "text": "Diagnostic imaging: Chest X-ray shows consolidation in right lower lobe consistent with pneumonia. Blood cultures pending. Prescribed amoxicillin-clavulanate 875mg/125mg twice daily for 7 days."
        },
        {
            "text": "Allergies: Penicillin (causes rash), Sulfa drugs (causes hives). No known food allergies. Patient should avoid these medications and inform all healthcare providers."
        },
        {
            "text": "Vital signs: Temperature 101.2°F, pulse 95 bpm, blood pressure 130/85 mmHg, oxygen saturation 96% on room air. Patient is febrile but hemodynamically stable."
        },
        {
            "text": "Assessment and plan: 1) Community-acquired pneumonia - continue antibiotics, monitor response. 2) Type 2 diabetes - check HbA1c, optimize glycemic control. 3) Hypertension - current medications adequate, continue monitoring."
        },
        {
            "text": "Surgical history: Appendectomy in 2010, cholecystectomy in 2015. No complications from previous surgeries. Patient tolerates general anesthesia well."
        },
        {
            "text": "Family history: Father with coronary artery disease (age 65), mother with type 2 diabetes (age 58), maternal grandmother with breast cancer (age 72). No known genetic disorders."
        },
        {
            "text": "Social history: Non-smoker, occasional alcohol use (1-2 drinks per week), no illicit drug use. Works as office manager, exercises 2-3 times per week. Lives with spouse."
        },
        {
            "text": "Review of systems: Constitutional - no weight loss, no fever. Cardiovascular - no chest pain, no palpitations. Respiratory - occasional shortness of breath with exertion. Gastrointestinal - no abdominal pain, no nausea."
        },
        {
            "text": "Medication reconciliation: Current medications include Lisinopril 10mg daily, Metformin 1000mg twice daily, Aspirin 81mg daily. Patient reports good adherence. No new medications started recently."
        },
        {
            "text": "Clinical decision: Based on patient's symptoms, physical examination, and imaging findings, diagnosis of bacterial pneumonia is confirmed. Treatment with antibiotics initiated. Patient counseled on importance of completing full course of antibiotics."
        },
        {
            "text": "Follow-up instructions: Return to clinic in 1 week for re-evaluation. Return immediately if symptoms worsen, develop difficulty breathing, or persistent fever. Continue current medications as prescribed."
        },
        {
            "text": "Patient education: Discussed importance of smoking cessation, regular exercise, and healthy diet. Provided educational materials on diabetes management and blood pressure control. Patient verbalized understanding."
        },
        {
            "text": "Progress note: Patient reports improvement in symptoms. Cough is less frequent, sputum production decreased. Vital signs stable. Plan to continue current treatment and reassess at next visit."
        },
        {
            "text": "Discharge summary: Patient admitted for acute exacerbation of COPD. Treated with bronchodilators, steroids, and antibiotics. Oxygen saturation improved from 88% to 95%. Discharged in stable condition with follow-up scheduled."
        }
    ]
    
    # Write to JSONL file
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in sample_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"Sample dataset created: {output_path}")
    print(f"Total samples: {len(sample_data)}")
    print("\nYou can now use this dataset for fine-tuning:")
    print(f"python fine_tune_qlora.py --dataset_path {output_path} --model_name mistralai/Mistral-7B-v0.1")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create a sample healthcare dataset")
    parser.add_argument("--output_path", type=str, default="data/sample_healthcare.jsonl",
                       help="Output path for the dataset file")
    
    args = parser.parse_args()
    create_sample_dataset(args.output_path)

