#!/usr/bin/env python3
import pandas as pd
import re
from pathlib import Path
from collections import Counter

# Paths
DATASET_PATH = "resources/dataset.csv"
PROFESSORS_PATH = "resources/professors_cleaned.csv"
TAGS_PATH = "resources/project_tags_cleaned.csv"
OUTPUT_PATH = "resources/dataset_cleaned.csv"

def load_mappings():
    """Load the mapping files."""
    professors_df = pd.read_csv(PROFESSORS_PATH)
    tags_df = pd.read_csv(TAGS_PATH)
    
    # Create professor mapping (dirty -> clean)
    professor_map = dict(zip(professors_df['Original Raw Value'].str.strip('"'), 
                            professors_df['Standardized Name'].str.strip('"')))
    
    # Create tag mapping (dirty -> clean) and category mapping
    tag_map = dict(zip(tags_df['Original Raw Value'].str.strip('"'), 
                      tags_df['Standardized Tag'].str.strip('"')))
    
    # Create mapping from tag to category
    tag_to_category = dict(zip(tags_df['Standardized Tag'].str.strip('"'),
                               tags_df['Top-Level Category'].str.strip('"')))
    
    # Create case-insensitive reverse lookup for standardized tags
    standardized_tags = tags_df['Standardized Tag'].str.strip('"').unique()
    tag_map_lower = {tag.lower(): tag for tag in standardized_tags}
    
    return professor_map, tag_map, tag_to_category, tag_map_lower

def clean_title(title):
    """
    Clean title: normalize spaces, capitalization.
    Note: Full typo correction with Spanish dictionary would require external library.
    This does basic cleaning.
    """
    if pd.isna(title):
        return ""
    
    # Remove extra spaces
    title = re.sub(r'\s+', ' ', str(title).strip())
    
    return title

def clean_professor_name(name, professor_map):
    """Clean professor name using the mapping."""
    if pd.isna(name) or name == "":
        return ""
    
    name = str(name).strip()
    return professor_map.get(name, name)

def clean_temas(temas_str, tag_map, tag_map_lower):
    """
    Clean Tema(s) column: split by semicolon, clean each tag, rejoin.
    Returns tuple: (cleaned_temas, list_of_cleaned_tags)
    """
    if pd.isna(temas_str) or temas_str == "":
        return "", []
    
    temas_str = str(temas_str).strip()
    if not temas_str:
        return "", []
    
    # Split by semicolon
    tags = [t.strip() for t in temas_str.split(";")]
    
    # Clean each tag
    cleaned_tags = []
    for tag in tags:
        if tag:
            # First try exact match
            if tag in tag_map:
                cleaned_tag = tag_map[tag]
            # Then try case-insensitive match
            elif tag.lower() in tag_map_lower:
                cleaned_tag = tag_map_lower[tag.lower()]
            else:
                cleaned_tag = tag
            cleaned_tags.append(cleaned_tag)
    
    # Rejoin with semicolon
    cleaned_temas = ";".join(cleaned_tags)
    
    return cleaned_temas, cleaned_tags

def get_domain_from_temas(cleaned_tags, tag_to_category):
    """
    Determine the domain based on tags.
    If multiple tags, choose the domain that has the most occurrences.
    """
    if not cleaned_tags:
        return ""
    
    # Get categories for each tag
    categories = [tag_to_category.get(tag, "") for tag in cleaned_tags]
    categories = [c for c in categories if c]  # Remove empty
    
    if not categories:
        return ""
    
    # If only one category, return it
    if len(categories) == 1:
        return categories[0]
    
    # If multiple categories, choose the most common
    counter = Counter(categories)
    most_common = counter.most_common(1)[0][0]
    
    return most_common

def infer_temas_from_title(title, keywords_to_tags, tag_map_lower):
    """
    Infer temas from title using keyword matching.
    Returns list of inferred tags.
    """
    if pd.isna(title) or title == "":
        return []
    
    title_lower = str(title).lower()
    matched_tags = set()
    
    for keyword, tag in keywords_to_tags.items():
        if keyword in title_lower:
            matched_tags.add(tag)
    
    return list(matched_tags)

def fill_missing_dates(row):
    """
    Fill missing dates: if one is empty, use the other.
    If both empty, leave empty. Don't override "-" (abandoned projects).
    Returns tuple (Fecha Consejo, Fecha Finalizacion)
    """
    consejo = row['Fecha Consejo']
    finalizacion = row['Fecha Finalizacion']
    
    # Convert NaN to empty string for easier comparison
    consejo_str = "" if pd.isna(consejo) else str(consejo).strip()
    finalizacion_str = "" if pd.isna(finalizacion) else str(finalizacion).strip()
    
    # If both empty, leave as is
    if not consejo_str and not finalizacion_str:
        return "", ""
    
    # If one is "-" (abandoned), don't override it
    if consejo_str == "-" or finalizacion_str == "-":
        return consejo_str, finalizacion_str
    
    # If consejo is empty but finalizacion has a date, fill consejo
    if not consejo_str and finalizacion_str:
        return finalizacion_str, finalizacion_str
    
    # If finalizacion is empty but consejo has a date, fill finalizacion
    if consejo_str and not finalizacion_str:
        return consejo_str, consejo_str
    
    # Both have values or both are "-"
    return consejo_str, finalizacion_str

def clean_project_type(tipo):
    """
    Clean project type:
    - Map PF/TL to PF
    - Keep PF and TL as is
    - Mark TD and TM for removal (return None)
    """
    if pd.isna(tipo):
        return None
    
    tipo_str = str(tipo).strip()
    
    # Map PF/TL to PF
    if tipo_str == "PF/TL":
        return "PF"
    
    # Keep PF and TL
    if tipo_str in ["PF", "TL"]:
        return tipo_str
    
    # Mark TD and TM for removal
    if tipo_str in ["TD", "TM"]:
        return None
    
    return None

def cleanup_dataset(df, professor_map, tag_map, tag_to_category, tag_map_lower):
    """Apply all cleaning transformations."""
    
    df = df.copy()
    
    # Define keyword to tag mappings for inference
    keywords_to_tags = {
        # Graphics and 3D
        'nerf': 'Computación Gráfica',
        'radiancia neural': 'Computación Gráfica',
        'renderización': 'Computación Gráfica',
        '3d': 'Computación Gráfica',
        
        # Image processing
        'médicas': 'Procesamiento de Imágenes',
        'análisis de imágenes': 'Procesamiento de Imágenes',
        'imágenes digitales': 'Procesamiento de Imágenes',
        'reconocimiento de caracteres': 'Procesamiento de Imágenes',
        'manuscritos': 'Procesamiento de Imágenes',
        
        # Web and security
        'seguridad en servicios': 'Seguridad en Sistemas',
        'seguridad en aplicaciones': 'Seguridad en Sistemas',
        'aplicaciones web': 'Desarrollo Web',
        'plataforma web': 'Desarrollo Web',
        'web': 'Desarrollo Web',
        
        # Testing and CI/CD
        'testing': 'Testing de Software',
        'integración continua': 'Verificación y Validación de Software',
        'validación': 'Verificación y Validación de Software',
        
        # AI and ML
        'inteligencia artificial': 'Inteligencia Artificial',
        'generativa': 'Inteligencia Artificial',
        'aprendizaje profundo': 'Machine Learning / Aprendizaje Automático',
        'aprendizaje automático': 'Machine Learning / Aprendizaje Automático',
        'chatbot': 'Chatbots',
        
        # Data and visualization
        'visualización': 'Visualización de Información',
        'comparación': 'Visualización de Información',
        
        # Business software
        'marketing': 'Ingeniería de Software',
        'reparto': 'Ingeniería de Software',
        'pymes': 'Ingeniería de Software',
        'sistema integral': 'Ingeniería de Software',
    }
    
    # 1. Clean Titulo column
    df['Titulo'] = df['Titulo'].apply(clean_title)
    
    # 2. Clean Director, Co-Director, Colaborador using professor mapping
    df['Director'] = df['Director'].apply(lambda x: clean_professor_name(x, professor_map))
    df['Co-Director'] = df['Co-Director'].apply(lambda x: clean_professor_name(x, professor_map))
    df['Colaborador'] = df['Colaborador'].apply(lambda x: clean_professor_name(x, professor_map))
    
    # 3. Clean Tema(s) column and determine domain
    temas_data = df['Tema(s)'].apply(lambda x: clean_temas(x, tag_map, tag_map_lower))
    df['Tema(s)'] = temas_data.apply(lambda x: x[0])
    cleaned_tags_list = temas_data.apply(lambda x: x[1])
    
    # 4. Infer missing temas from title
    inferred_temas = df.apply(lambda row: infer_temas_from_title(row['Titulo'], keywords_to_tags, tag_map_lower) 
                               if (pd.isna(row['Tema(s)']) or row['Tema(s)'] == '') 
                               else [], axis=1)
    
    # Update temas and tags for rows with inference
    for idx, inferred in inferred_temas.items():
        if inferred:
            df.at[idx, 'Tema(s)'] = ";".join(inferred)
            cleaned_tags_list.at[idx] = inferred
    
    # 5. Set Area o Dominio de Aplicacion based on Tema(s)
    df['Area o Dominio de Aplicacion'] = cleaned_tags_list.apply(
        lambda tags: get_domain_from_temas(tags, tag_to_category)
    )
    
    # 6. Fill missing dates
    date_fills = df.apply(fill_missing_dates, axis=1)
    df['Fecha Consejo'] = date_fills.apply(lambda x: x[0])
    df['Fecha Finalizacion'] = date_fills.apply(lambda x: x[1])
    
    # 7. Clean project type
    df['Tipo de proyecto'] = df['Tipo de proyecto'].apply(clean_project_type)
    
    # Remove rows where project type was TD or TM (now None)
    df = df[df['Tipo de proyecto'].notna()]
    
    return df

def main():
    print("Loading data...")
    df = pd.read_csv(DATASET_PATH)
    
    print("Loading mappings...")
    professor_map, tag_map, tag_to_category, tag_map_lower = load_mappings()
    
    print("Cleaning dataset...")
    df_cleaned = cleanup_dataset(df, professor_map, tag_map, tag_to_category, tag_map_lower)
    
    print(f"Saving cleaned dataset to {OUTPUT_PATH}...")
    df_cleaned.to_csv(OUTPUT_PATH, index=False)
    
    print("Done!")
    print(f"Processed {len(df_cleaned)} rows")

if __name__ == "__main__":
    main()
