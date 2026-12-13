from typing import Dict, Optional


CATEGORY_GUIDANCE: Dict[str, Dict[str, object]] = {
    "plastic": {
        "recycling_instructions": [
            "Check local municipal recycling rules for accepted plastic resin codes.",
            "Empty liquids and rinse food residue before placing in recycling.",
        ],
        "disposal_recommendations": [
            "Place clean, dry, accepted plastics in the dry recycling bin.",
            "Dispose of heavily food-soiled or non-recyclable film plastics in general waste as locally advised.",
        ],
        "environmental_benefits": [
            "Reduces virgin petroleum extraction and lowers greenhouse gas emissions.",
            "Prevents plastic litter from entering drains, soil, and waterways.",
        ],
        "handling_tips": [
            "Crush empty bottles to save collection space where safe.",
            "Keep sharp or chemical-contaminated containers separate.",
        ],
    },
    "paper": {
        "recycling_instructions": [
            "Keep paper clean, dry, and free of oil or food stains.",
            "Bundle clean paper and place it in paper recycling.",
        ],
        "disposal_recommendations": [
            "Separate wet or heavily food-contaminated paper into compost or general waste according to local rules.",
        ],
        "environmental_benefits": [
            "Saves trees and reduces water and energy usage compared to virgin pulp.",
        ],
        "handling_tips": [
            "Avoid mixing wet tissues or napkins with clean recyclable paper.",
        ],
    },
    "cardboard": {
        "recycling_instructions": [
            "Flatten cardboard boxes completely.",
            "Remove packing tape or excess non-paper inserts if required locally.",
        ],
        "disposal_recommendations": [
            "Keep cardboard dry and send it to cardboard or paper recycling.",
            "Separate grease-soaked or wet cardboard according to local guidelines.",
        ],
        "environmental_benefits": [
            "Extends fiber recovery cycles and reduces landfill volume.",
        ],
        "handling_tips": [
            "Store flat cardboard in a dry area until pickup or drop-off.",
        ],
    },
    "glass": {
        "recycling_instructions": [
            "Rinse glass bottles and jars and follow local glass sorting rules.",
        ],
        "disposal_recommendations": [
            "Handle broken glass carefully and follow local collection instructions.",
        ],
        "environmental_benefits": [
            "Glass can be recycled repeatedly without losing purity when sorted properly.",
        ],
        "handling_tips": [
            "Wear protective gloves when handling broken glass. Never put loose shards directly into bags.",
        ],
    },
    "metal": {
        "recycling_instructions": [
            "Separate recyclable metal cans and clean aluminum or steel items.",
            "Rinse food or drink cans lightly before recycling.",
        ],
        "disposal_recommendations": [
            "Send clean metal containers to metal or dry recycling collection.",
        ],
        "environmental_benefits": [
            "Recycling aluminum and steel saves energy compared to mining and smelting ore.",
        ],
        "handling_tips": [
            "Watch out for sharp lids or cut edges on metal cans.",
        ],
    },
    "trash": {
        "recycling_instructions": [
            "Check whether the item can be reused, repaired, or accepted in local recycling streams.",
        ],
        "disposal_recommendations": [
            "Dispose of non-recyclable general waste in designated general waste bins.",
            "Keep e-waste, batteries, and hazardous items separate from regular household trash.",
        ],
        "environmental_benefits": [
            "Prevents contamination of clean recyclable batches like paper, metal, and glass.",
        ],
        "handling_tips": [
            "Tie waste bags securely before disposal.",
        ],
    },
}


def get_recycling_advice(
    category: str, plastic_condition: Optional[str] = None
) -> Dict[str, object]:
    """Return category-specific recycling and disposal guidance."""

    normalized_category = category.strip().lower()

    base = CATEGORY_GUIDANCE.get(
        normalized_category,
        {
            "recycling_instructions": ["Check local municipal waste sorting guidelines."],
            "disposal_recommendations": ["Dispose of safely according to local rules."],
            "environmental_benefits": ["Proper waste segregation reduces landfill burden."],
            "handling_tips": ["Handle waste carefully and keep hazardous items separate."],
        },
    )

    advice = {
        "category": category,
        "plastic_condition": plastic_condition,
        "recycling_instructions": list(base["recycling_instructions"]),
        "disposal_recommendations": list(base["disposal_recommendations"]),
        "environmental_benefits": list(base["environmental_benefits"]),
        "handling_tips": list(base["handling_tips"]),
        "condition_note": None,
    }

    if normalized_category == "plastic":
        if plastic_condition == "Clean Plastic":
            advice["condition_note"] = (
                "Clean Plastic detected: Keep it dry and place it in the appropriate "
                "recycling stream if accepted locally."
            )
        elif plastic_condition == "Dirty Plastic":
            advice["condition_note"] = (
                "Dirty Plastic detected: Clean it if practical and locally accepted, "
                "or separate it for appropriate disposal."
            )
        elif plastic_condition == "Uncertain":
            advice["condition_note"] = (
                "Plastic cleanliness is uncertain: Check for food residue or moisture "
                "before mixing it with clean recyclables."
            )

    return advice
