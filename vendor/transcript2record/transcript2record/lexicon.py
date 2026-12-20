"""Domain knowledge: how each form field is *asked* (question cues) and how its
values are *said* (value lexicons). Hindi, Hinglish and English variants plus
ASR mis-spellings observed in real transcripts. Extend this file to adapt the
pipeline to new forms or new interviewers — no code changes needed.

Cue format per field:
  cues     : phrases; a matched phrase scores 1 + 0.5*(words-1)
  requires : list of phrase-groups; each group must match at least once
  forbid   : phrases that disqualify the question for this field
  inherit  : take the question of another field (child fields)
"""

HUSBAND_FATHER = ["पति", "पती", "पिता", "पापा", "husband", "father", "हस्बैंड", "उनका", "उनके", "फादर"]
PHONE = ["फोन", "नंबर", "नमर", "मोबाइल", "mobile", "phone", "number", "contact", "नम्बर"]
CANCER = ["cancer", "कैंसर", "केंसर", "कैन्सर"]
MOUTH = ["मुंह", "मुँह", "मुह"]

FIELD_CUES: dict[str, dict] = {
    "name": {"cues": ["आपका नाम", "नाम क्या", "your name", "name"], "forbid": HUSBAND_FATHER},
    "age": {"cues": ["उमर", "उम्र", "आयु", "age", "कितने साल"]},
    "dob": {"cues": ["डेट ऑफ बर्थ", "date of birth", "जन्म तिथि", "जन्मतिथि", "dob", "birth", "बर्थ"]},
    "sex": {"cues": ["gender", "जेंडर", "लिंग", "sex"]},
    "education": {"cues": ["पढ़ाई", "पढाई", "education", "qualification", "पढ़े", "पढ़ी", "पढ़ाई की"]},
    "occupation": {"cues": ["जॉब", "job", "occupation", "नौकरी", "क्या काम", "काम करते", "काम करती", "profession"]},
    "marital_status": {"cues": ["शादी", "married", "विवाह", "marital", "शादीशुदा"]},
    "address": {"cues": ["एड्रेस", "address", "कहां रहते", "कहाँ रहती", "कहां रहती", "कहाँ से", "पता", "पता क्या", "पता बताइए"]},
    "self_mobile_no": {"cues": PHONE + ["अपना फोन", "आपका नंबर"], "forbid": HUSBAND_FATHER},
    "foh_name": {"cues": ["पति का नाम", "पती का नाम", "पिता का नाम", "पिताजी का नाम", "husband", "father", "पति", "पती", "पिता", "पिताजी"],
                 "forbid": PHONE},
    "foh_mobile_no": {"cues": PHONE, "requires": [HUSBAND_FATHER]},
    "monthly_fam_income": {"cues": ["इनकम", "इंकम", "income", "आमदनी", "कमाई", "salary", "तनख्वाह", "फैमिली इंकम"]},
    "health_insurance": {"cues": ["insurance", "इंश्योरेंस", "बीमा", "आयुष्मान", "आयुश्मान", "esic", "ayushman"]},
    "weight": {"cues": ["वजन", "वज़न", "weight", "वेट"], "forbid": ["कम", "घटा", "loss", "घट"]},
    "height": {"cues": ["height", "हाइट", "लंबाई", "कद"], "forbid": ["weight", "वजन", "वज़न", "वेट"]},
    "pulse": {"cues": ["pulse", "पल्स", "नब्ज", "नाड़ी", "heart rate"]},
    "rr": {"cues": ["respiratory rate", "respiration", "सांस की गति", "rr"]},
    "bp": {"cues": ["bp", "बीपी", "blood pressure", "ब्लड प्रेशर"],
           "forbid": ["बिमारी", "diabetes", "डाइबिटीज", "डायबिटीज", "शुगर"]},
    "past_medical_history": {"cues": ["diabetes", "डाइबिटीज", "डायबिटीज", "शुगर", "बीपी", "हाइपर", "hypertension",
                                      "बिमारी रही", "लंबे बिमारी", "medical history", "पहले कोई बिमारी"]},
    "pmh_duration": {"cues": ["कब से", "कितने समय से", "कितने साल से", "duration"], "inherit": "past_medical_history"},
    "ever_screened_cancer": {"cues": ["जांच", "जाँच", "screening", "स्क्रीनिंग", "चेकअप", "टेस्ट", "checkup"],
                             "requires": [CANCER]},
    "screened_cancer_types": {"cues": ["किस cancer", "किस कैंसर", "कौन सा cancer", "कौन से cancer",
                                       "कौन सा कैंसर", "which cancer"], "inherit": "ever_screened_cancer"},
    "family_history_cancer": {"cues": ["family", "फैमिली", "परिवार", "घर में", "खानदान"], "requires": [CANCER]},
    "consume_tobacco_or_alcohol": {"cues": ["शराब", "तंबाकू", "तम्बाकू", "alcohol", "tobacco", "गुटखा", "बीड़ी",
                                            "सिगरेट", "दारू", "नशा"]},
    "tobacco_use": {"cues": ["तंबाकू", "तम्बाकू", "tobacco", "गुटखा", "खैनी", "बीड़ी", "सिगरेट", "smoke", "स्मोक"]},
    "physical_activity": {"cues": ["एक्सरसाइज", "exercise", "व्यायाम", "योगा", "योग", "walk", "टहल",
                                   "physical activity", "कसरत", "शारीरिक मेहनत", "मेहनत", "घूमना", "चलना", "दौड़ना"]},
    "alcohol_consumption": {"cues": ["शराब", "alcohol", "दारू", "drink", "ड्रिंक"], "forbid": ["exercise", "एक्सरसाइज", "कसरत", "मेहनत"]},
    "diet_pattern": {"cues": ["वेजिटेरियन", "vegetarian", "शाकाहारी", "मास", "मांस", "नॉन वेज", "non veg",
                              "खाना खाती", "खाना खाते", "खाने में", "diet"]},
    "frequent_fried_processed_food": {"cues": ["फ्राइड", "fried", "तला", "तली", "processed", "पैकेट"]},
    # "भार का खाना" is an observed ASR rendering of "बाहर का खाना" (outside food)
    "fast_food_habit": {"cues": ["fast food", "फास्ट फूड", "बाहर का खाना", "भार का खाना", "junk", "जंक"]},
    "unexplained_weight_loss": {"cues": ["वजन कम", "वज़न कम", "weight loss", "वजन घट", "दुबले", "कम हुआ", "कम हो रहा"],
                                "requires": [["वजन", "वज़न", "weight"]]},
    "persistent_fever_fatigue": {"cues": ["बुखार", "fever", "थकान", "fatigue", "कमजोरी"]},
    "non_healing_ulcer": {"cues": ["घाव", "ठीक ना", "ठीक न", "ulcer", "wound", "भर नहीं"]},
    "lump_or_swelling": {"cues": ["सूजन", "गांठ", "गाठ", "lump", "swelling", "गिल्टी"]},
    "persistent_pain": {"cues": ["दर्द", "pain"]},
    "bleeding_any_site": {"cues": ["खून", "bleeding", "ब्लीडिंग", "रक्त"]},
    "known_chronic_illness": {"cues": ["लगातार", "chronic", "लंबी बिमारी", "tb", "टीबी", "पुरानी बिमारी"]},
    "difficulty_opening_mouth": {"cues": ["मुंह खोलने", "खोलने", "open mouth", "मुँह खोल"]},
    "white_or_red_patch_mouth": {"cues": ["सफेद", "लाल", "white", "red", "patch", "धब्बा"]},
    "mouth_ulcer_over_2_weeks": {"cues": ["दो हफ्ते", "2 हफ्ते", "two weeks", "हफ्ते से", "छाला"]},
    "difficulty_chewing_swallowing": {"cues": ["चबाने", "निगलने", "chewing", "swallow", "निगल"]},
}

# Child fields whose value comes from the parent's question/answer.
CUE_ALIAS = {
    "bp_systolic": "bp", "bp_diastolic": "bp",
    "pmh_conditions": "past_medical_history", "pmh_other_specify": "past_medical_history",
    "family_history_specify": "family_history_cancer",
    "tobacco_alcohol_duration": "consume_tobacco_or_alcohol",
    "tobacco_duration": "tobacco_use",
    "health_insurance_other": "health_insurance",
}

# ---------------------------------------------------------------------------
# Answer vocabulary
# ---------------------------------------------------------------------------
NEG_WORDS = ["नहीं", "नही", "ना", "नो", "no", "nahi", "nahin", "never", "नेवर", "nope"]
AFF_WORDS = ["हाँ", "हां", "हा", "जी", "yes", "haan", "han", "ha", "हम्म", "यस", "बिल्कुल", "जरूर"]
INTERROGATIVES = ["क्या", "कितना", "कितनी", "कितने", "कहां", "कहाँ", "कौन", "किस", "कब", "कैसे", "क्यों",
                  "बताइए", "बताईएगा", "बताएं", "बता", "what", "how", "which", "when", "where", "who"]
SECOND_PERSON = ["आप", "आपका", "आपकी", "आपके", "आपको", "आपने", "आपसे", "अपना", "अपनी", "अपने",
                 "तुम", "तुम्हारा", "you", "your"]
FIRST_PERSON = ["मैं", "मैंने", "मेरा", "मेरी", "मेरे", "हूं", "हूँ", "हु"]

# Value lexicons: canonical schema value -> spoken variants. Order matters
# (first match wins where values overlap, e.g. "नॉन वेज" before "वेज").
VALUE_LEX: dict[str, dict[str, list[str]]] = {
    "marital_status": {
        "Widowed": ["विधवा", "विधुर", "widow", "widowed", "गुज़र गए", "नहीं रहे"],
        "Divorced/Separated": ["तलाक", "divorce", "divorced", "separated", "अलग रहते", "अलग रहती"],
        "Single": ["अविवाहित", "unmarried", "single", "कुंवारा", "कुंवारी"],
        "Married": ["शादीशुदा", "married", "विवाहित"],
    },
    "health_insurance": {
        "Ayushman": ["आयुष्मान", "आयुश्मान", "ayushman", "pmjay", "गोल्डन कार्ड"],
        "ESIC": ["esic", "ईएसआईसी", "ईएसआई", "esi"],
        "Other": ["cghs", "private", "प्राइवेट", "lic", "कंपनी", "company", "mediclaim", "स्टार"],
    },
    "tobacco_use": {
        "Smoked": ["बीड़ी", "बीडी", "सिगरेट", "smoke", "स्मोक", "हुक्का", "cigarette", "bidi"],
        "Smokeless": ["गुटखा", "खैनी", "पान", "ज़र्दा", "जर्दा", "gutkha", "khaini", "तंबाकू खाते", "मसाला"],
    },
    "alcohol_consumption": {
        "Regular": ["रोज", "रोज़", "daily", "हर हफ्ते", "regular", "weekly", "रेगुलर"],
        "Occasional": ["कभी कभी", "कभी-कभी", "occasionally", "sometimes", "पार्टी"],
    },
    "physical_activity": {
        "Regular": ["रोज", "रोज़", "डेली", "daily", "regular", "रेगुलर", "हर दिन", "रोजाना"],
        "Occasional": ["कभी कभी", "कभी-कभी", "occasionally", "sometimes", "कभी कबार"],
        "Sedentary": ["बिल्कुल नहीं", "बिल्कुली नहीं", "नहीं हो पाती", "नहीं हो पाता", "never"],
    },
    "diet_pattern": {
        "Mixed": ["नॉन वेज", "non veg", "nonveg", "non vegetarian", "मांस", "मास", "चिकन", "मटन", "मछली", "अंडा", "egg", "mixed", "mix", "मिक्स", "दोनों", "both"],
        "Predominantly vegetarian": ["वेजिटेरियन", "vegetarian", "शाकाहारी", "वेज", "veg"],
    },
    "screened_cancer_types": {
        "Breast": ["ब्रेस्ट", "breast", "स्तन"],
        "Oral": ["oral", "ओरल", "मुंह", "मुँह"],
        "Cervical": ["सर्वाइकल", "cervical", "cervix", "पैप", "pap", "बच्चेदानी", "गर्भाशय"],
    },
    "pmh_conditions": {
        "Diabetes": ["डायबिटीज", "डाइबिटीज", "शुगर", "sugar", "diabetes", "मधुमेह"],
        "Hypertension": ["बीपी", "bp", "हाइपर", "hypertension", "ब्लड प्रेशर", "htn", "हाई बीपी"],
        "Other": ["थायराइड", "thyroid", "अस्थमा", "asthma", "दमा", "टीबी", "tb", "किडनी", "दिल"],
    },
}

# Value to use when the answer is a plain negation.
NEGATIVE_VALUE = {
    "health_insurance": "None",
    "tobacco_use": "No",
    "alcohol_consumption": "Never",
    "physical_activity": "Sedentary",
}

# Yes/No questions whose answer maps to an enum.
POLARITY_MAP = {"marital_status": {"Y": "Married", "N": "Single"}}

PLACES = {
    "Greater Noida": ["ग्रेटर नोएडा", "ग्रेटर नोइडा", "greater noida", "ग्रेनो"],
    "Noida": ["नोएडा", "नोइडा", "नौइडा", "नोयडा", "noida"],
    "Ghaziabad": ["गाजियाबाद", "ग़ाज़ियाबाद", "ghaziabad"],
    "Delhi": ["दिल्ली", "देहली", "delhi"],
    "Dadri": ["दादरी", "dadri"],
    "Bulandshahr": ["बुलंदशहर", "bulandshahr"],
    "Meerut": ["मेरठ", "meerut"],
    "Faridabad": ["फरीदाबाद", "faridabad"],
    "Gurugram": ["गुरुग्राम", "गुड़गांव", "gurgaon", "gurugram"],
    "Hapur": ["हापुड़", "hapur"],
    "Aligarh": ["अलीगढ़", "aligarh"],
    "Jewar": ["जेवर", "jewar"],
    "Bareilly": ["बरेली", "bareilly", "बुरेली"],
}

EDUCATION = {
    "Illiterate": ["अनपढ़", "illiterate", "नहीं पढ़ी", "नहीं पढ़ा"],
    "Primary": ["पांचवी", "पाँचवीं", "primary", "प्राइमरी"],
    "8th": ["आठवीं", "8th"],
    "10th": ["दसवीं", "हाई स्कूल", "high school", "10th", "मैट्रिक"],
    "12th": ["बारहवीं", "इंटर", "intermediate", "12th"],
    "Graduate": ["ग्रेजुएट", "graduate", "graduation", "बीए", "बीएससी", "बीकॉम"],
    "Postgraduate": ["पोस्ट ग्रेजुएट", "post graduate", "एमए", "एमएससी"],
}

OCCUPATION = {
    "Homemaker": ["गृहिणी", "हाउसवाइफ", "housewife", "homemaker", "घर का काम", "घर पर"],
    "Farmer": ["किसान", "खेती", "farmer"],
    "Labourer": ["मजदूर", "मज़दूरी", "labour", "labourer"],
    "Student": ["स्टूडेंट", "student", "पढ़ाई करती", "पढ़ाई करता"],
    "Teacher": ["टीचर", "teacher", "अध्यापक"],
    "Business": ["बिज़नेस", "बिजनेस", "business", "दुकान"],
    "Doctor": ["डॉक्टर", "doctor"],
    "Unemployed": ["बेरोजगार", "unemployed", "कुछ नहीं करते"],
}

FEMALE_CUES = ["माम", "मैम", "मैडम", "madam", "maam", "mam", "ma'am", "दीदी", "बहन", "आंटी", "बहनजी",
               "पति का", "पती का", "husband", "हस्बैंड"]
MALE_CUES = ["सर", "sir", "भैया", "अंकल", "uncle", "पत्नी", "wife", "वाइफ"]

# Filler words dropped before transliterating free-text answers.
STOPWORDS = ["मैं", "मैंने", "हूं", "हूँ", "है", "हैं", "किया", "हुआ", "जी", "कम", "मेरा", "मेरी", "मेरे", "तो",
             "में", "का", "की", "के", "और", "हाँ", "हां", "करती", "करता", "करते", "रहती", "रहता", "से", "ने",
             "वो", "ये", "यह", "भी", "i", "am", "is", "the", "a", "my", "do", "in", "ok", "okay"]

HINDI_MONTHS = {
    1: ["जनवरी", "january", "jan"], 2: ["फरवरी", "february", "feb"], 3: ["मार्च", "march", "mar"],
    4: ["अप्रैल", "april", "apr"], 5: ["मई", "may"], 6: ["जून", "june", "jun"],
    7: ["जुलाई", "july", "jul"], 8: ["अगस्त", "august", "aug"], 9: ["सितंबर", "september", "sep", "sept"],
    10: ["अक्टूबर", "october", "oct"], 11: ["नवंबर", "november", "nov"], 12: ["दिसंबर", "december", "dec"],
}

# Plausible ranges used to reject garbled numbers (in addition to schema min/max).
RANGES = {
    "age": (0, 120), "weight": (2, 250), "height": (40, 230), "pulse": (30, 220), "rr": (5, 60),
    "bp_systolic": (60, 260), "bp_diastolic": (30, 160), "monthly_fam_income": (0, 1e9), "bmi": (8, 80),
}
