"""
Examples of different types of healthcare data you can use for training.
This script demonstrates various data formats and types.
"""

import json
import os

def create_example_datasets():
    """Create example datasets for different healthcare data types."""
    
    os.makedirs("data/examples", exist_ok=True)
    
    # 1. Clinical Notes
    clinical_notes = [
        {"text": "Progress Note: Patient is a 65-year-old male with history of hypertension and diabetes. Presents with acute chest pain. Physical exam reveals normal heart sounds. Plan: Continue current medications, follow-up in 1 week."},
        {"text": "Discharge Summary: Patient admitted for acute myocardial infarction. Treated with PCI and dual antiplatelet therapy. Discharged in stable condition with medications: Aspirin 81mg daily, Clopidogrel 75mg daily."},
        {"text": "Admission Note: 45-year-old female presents with 3-day history of productive cough, fever, and shortness of breath. Chest X-ray shows right lower lobe consolidation. Diagnosis: Community-acquired pneumonia."}
    ]
    
    # 2. Medical Q&A
    medical_qa = [
        {"text": "Question: What are the symptoms of diabetes? Answer: Common symptoms include increased thirst, frequent urination, unexplained weight loss, fatigue, blurred vision, and slow-healing sores."},
        {"text": "Question: How is hypertension treated? Answer: Treatment typically includes lifestyle modifications such as diet and exercise, along with medications like ACE inhibitors, beta-blockers, or diuretics."},
        {"text": "Question: What causes chest pain? Answer: Chest pain can be caused by various conditions including heart attack, angina, pulmonary embolism, pneumonia, or musculoskeletal issues. Immediate medical evaluation is recommended."}
    ]
    
    # 3. Medication Information
    medications = [
        {"text": "Medications: Metformin 500mg twice daily for type 2 diabetes, Lisinopril 10mg daily for hypertension, Atorvastatin 20mg daily for hyperlipidemia. All medications well-tolerated."},
        {"text": "Treatment Plan: Start patient on Sertraline 50mg daily for depression. Increase to 100mg after 2 weeks if well-tolerated. Monitor for side effects including nausea, insomnia, and sexual dysfunction."},
        {"text": "Prescription: Amoxicillin-clavulanate 875mg/125mg twice daily for 7 days for bacterial pneumonia. Patient counseled on importance of completing full course."}
    ]
    
    # 4. Lab Results & Vital Signs
    lab_results = [
        {"text": "Lab Results: Complete Blood Count - Hemoglobin 14.2 g/dL (normal), White Blood Cell count 7.5 x 10^9/L (normal), Platelets 250,000/μL (normal). All values within normal limits."},
        {"text": "Vital Signs: Blood pressure 120/80 mmHg, heart rate 72 bpm, respiratory rate 16/min, temperature 98.6°F, oxygen saturation 98% on room air. All vital signs stable."},
        {"text": "Blood Chemistry: Glucose 95 mg/dL (normal), Creatinine 1.0 mg/dL (normal), BUN 15 mg/dL (normal), Sodium 140 mEq/L (normal). Comprehensive metabolic panel within normal limits."}
    ]
    
    # 5. Medical History
    medical_history = [
        {"text": "Medical History: Type 2 diabetes mellitus (diagnosed 2010), hypertension (diagnosed 2015), hyperlipidemia (diagnosed 2018). Surgical history: Appendectomy (2005), cholecystectomy (2012). Allergies: Penicillin (causes rash)."},
        {"text": "Family History: Father with coronary artery disease (age 65), mother with type 2 diabetes (age 58), maternal grandmother with breast cancer (age 72). No known genetic disorders."},
        {"text": "Social History: Non-smoker, occasional alcohol use (1-2 drinks per week), no illicit drug use. Works as office manager, exercises 2-3 times per week. Lives with spouse."}
    ]
    
    # 6. Medical Definitions
    definitions = [
        {"text": "Myocardial infarction, commonly known as a heart attack, occurs when blood flow to the heart muscle is blocked, usually by a blood clot. Symptoms include chest pain, shortness of breath, and nausea. Treatment may include medications, angioplasty, or bypass surgery."},
        {"text": "Hypertension, or high blood pressure, is a condition where the force of blood against artery walls is consistently too high. It's diagnosed when blood pressure readings are consistently above 130/80 mmHg. Treatment includes lifestyle changes and medications."},
        {"text": "Pneumonia is an infection that inflames air sacs in one or both lungs, which may fill with fluid. Symptoms include cough with phlegm, fever, chills, and difficulty breathing. Treatment depends on the cause and severity."}
    ]
    
    # 7. Specialized Domains
    specialized = [
        {"text": "Cardiology Note: Patient with history of atrial fibrillation presents for routine follow-up. Currently on Apixaban 5mg twice daily for stroke prevention. Echocardiogram shows normal left ventricular function. Continue current anticoagulation."},
        {"text": "Oncology Note: 55-year-old female with stage II breast cancer. Completed 6 cycles of adjuvant chemotherapy (AC-T regimen). Follow-up imaging shows no evidence of recurrence. Continue surveillance with annual mammography."},
        {"text": "Pediatrics Note: 8-year-old male presents with 5-day history of fever, sore throat, and fatigue. Physical exam reveals exudative tonsillitis and cervical lymphadenopathy. Rapid strep test positive. Prescribed amoxicillin 50mg/kg/day for 10 days."}
    ]
    
    # Save all example datasets
    datasets = {
        "clinical_notes.jsonl": clinical_notes,
        "medical_qa.jsonl": medical_qa,
        "medications.jsonl": medications,
        "lab_results.jsonl": lab_results,
        "medical_history.jsonl": medical_history,
        "definitions.jsonl": definitions,
        "specialized.jsonl": specialized,
    }
    
    for filename, data in datasets.items():
        filepath = f"data/examples/{filename}"
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"Created: {filepath} ({len(data)} samples)")
    
    # Create a combined dataset
    all_data = []
    for data in datasets.values():
        all_data.extend(data)
    
    combined_path = "data/examples/combined_healthcare.jsonl"
    with open(combined_path, 'w', encoding='utf-8') as f:
        for item in all_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"\nCreated combined dataset: {combined_path} ({len(all_data)} samples)")
    
    print("\n" + "="*60)
    print("Example datasets created successfully!")
    print("="*60)
    print("\nYou can now use any of these datasets for fine-tuning:")
    print("  python fine_tune_mistral.py --dataset_path data/examples/clinical_notes.jsonl")
    print("  python fine_tune_mistral.py --dataset_path data/examples/combined_healthcare.jsonl")
    print("\nFor more information, see DATA_GUIDE.md")


if __name__ == "__main__":
    create_example_datasets()

