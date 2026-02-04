"""
Prompt generation utilities for conversational responses.
Provides varied, natural language prompts to avoid repetition.
"""

from typing import List
import random


# Varied prompts for asking for more symptoms
MORE_SYMPTOMS_PROMPTS = [
    "Are there any other symptoms you can tell me about?",
    "Can you share any additional symptoms you've noticed?",
    "What other symptoms are you experiencing?",
    "Any other symptoms you'd like to mention?",
    "Is there anything else you're feeling?",
    "Tell me about any other symptoms.",
]


def get_more_symptoms_prompt() -> str:
    """
    Get a random prompt asking for more symptoms.
    
    Returns:
        A natural language prompt asking for additional symptoms
    """
    return random.choice(MORE_SYMPTOMS_PROMPTS)


# Varied prompts for when multiple diseases match
MULTIPLE_CONDITIONS_PROMPTS = [
    "These symptoms could match several conditions. To narrow it down, are there any other symptoms you can tell me about?",
    "I see several possible conditions. Can you share any additional symptoms to help me narrow it down?",
    "Your symptoms suggest a few different possibilities. What other symptoms have you noticed?",
    "There are a few conditions that could match. Any other symptoms you'd like to add?",
]


def get_multiple_conditions_prompt() -> str:
    """
    Get a prompt when multiple diseases have similar scores.
    
    Returns:
        A natural language prompt asking for more information
    """
    return random.choice(MULTIPLE_CONDITIONS_PROMPTS)


# Missing data responses
MISSING_DATA_RESPONSES = {
    "treatment": "I don't have information about treatments for {disease} in my database yet. Please consult a healthcare provider for treatment options.",
    "precaution": "I don't have information about precautions for {disease} in my database yet. Please consult a healthcare provider for guidance.",
    "description": "I don't have detailed information about {disease} in my database yet. Please consult a healthcare provider or medical resources for more information.",
    "symptoms": "I don't have information about symptoms for {disease} in my database yet. Please consult a healthcare provider or medical resources for more information.",
    "disease": "I don't have information about {disease} in my database yet. Please consult a healthcare provider for accurate information.",
}


def get_missing_data_response(data_type: str, disease_name: str = "") -> str:
    """
    Get a response when requested data is missing from the database.
    
    Args:
        data_type: Type of missing data ("treatment", "precaution", "description", "disease")
        disease_name: Name of the disease (optional)
    
    Returns:
        A polite response indicating the data is not available
    """
    template = MISSING_DATA_RESPONSES.get(data_type, "I don't have that information in my database yet. Please consult a healthcare provider.")
    return template.format(disease=disease_name) if disease_name else template

