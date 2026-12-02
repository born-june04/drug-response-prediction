#!/usr/bin/env python3
"""
Expand drug SMILES coverage by querying PubChem API for unmatched drugs.
Reads missing drugs from pancacer.csv that aren't in classification_input.csv,
queries PubChem for canonical SMILES, and creates an expanded SMILES file.
"""

import csv
import time
import urllib.request
import urllib.parse
import json
import os

PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

def search_pubchem_by_name(drug_name, retries=3):
    """Search PubChem by drug name and return canonical SMILES."""
    # Clean name for URL
    encoded = urllib.parse.quote(drug_name)
    url = f"{PUBCHEM_BASE}/compound/name/{encoded}/property/CanonicalSMILES,IsomericSMILES/JSON"
    
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Python/DrugMapping'})
            with urllib.request.urlopen(req, timeout=10) as response:
                data = json.loads(response.read().decode())
                props = data['PropertyTable']['Properties'][0]
                canonical = props.get('CanonicalSMILES', '')
                isomeric = props.get('IsomericSMILES', '')
                cid = props.get('CID', '')
                return canonical, isomeric, cid
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, None, None
            time.sleep(1)
        except Exception as e:
            time.sleep(1)
    return None, None, None


def main():
    # 1. Load existing drugs from classification_input.csv
    existing_drugs = {}
    with open('src/smiles/classification_input.csv') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            existing_drugs[row[1]] = row  # key: drug name
    
    print(f"Existing drugs in classification_input.csv: {len(existing_drugs)}")
    
    # 2. Also load GDSC_drug_smiles.csv for additional matches
    gdsc_smiles = {}
    with open('data/GDSC_drug_smiles.csv') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if len(row) >= 5:
                gdsc_smiles[row[1]] = {
                    'drug_id': row[0],
                    'pubchem': row[2],
                    'isosmiles': row[3],
                    'canonical': row[4] if len(row) > 4 else row[3]
                }
    
    print(f"Drugs in GDSC_drug_smiles.csv: {len(gdsc_smiles)}")
    
    # 3. Get all drugs from pancacer.csv
    pancacer_drugs = set()
    with open('data/pancacer.csv') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            pancacer_drugs.add(row[0])  # Drug Name
    
    print(f"Drugs in pancacer.csv: {len(pancacer_drugs)}")
    
    # 4. Find missing drugs
    missing = pancacer_drugs - set(existing_drugs.keys())
    print(f"Missing drugs: {len(missing)}")
    
    # 5. Try to match from GDSC_drug_smiles first (no API needed)
    found_from_gdsc = {}
    still_missing = []
    for drug in sorted(missing):
        if drug in gdsc_smiles:
            info = gdsc_smiles[drug]
            if info['canonical'] and info['canonical'].strip():
                found_from_gdsc[drug] = info
            elif info['isosmiles'] and info['isosmiles'].strip():
                info['canonical'] = info['isosmiles']
                found_from_gdsc[drug] = info
            else:
                still_missing.append(drug)
        else:
            still_missing.append(drug)
    
    print(f"Found from GDSC_drug_smiles: {len(found_from_gdsc)}")
    print(f"Still need PubChem lookup: {len(still_missing)}")
    
    # 6. Query PubChem for remaining drugs
    found_from_pubchem = {}
    not_found = []
    
    for i, drug in enumerate(still_missing):
        print(f"  [{i+1}/{len(still_missing)}] Querying: {drug}...", end=" ")
        canonical, isomeric, cid = search_pubchem_by_name(drug)
        
        if canonical:
            found_from_pubchem[drug] = {
                'canonical': canonical,
                'isomeric': isomeric or canonical,
                'cid': cid
            }
            print(f"FOUND (CID: {cid})")
        else:
            not_found.append(drug)
            print("NOT FOUND")
        
        time.sleep(0.25)  # Rate limiting
    
    print(f"\nPubChem found: {len(found_from_pubchem)}")
    print(f"Not found anywhere: {len(not_found)}")
    
    # 7. Write expanded classification_input.csv
    output_path = 'data/classification_input_expanded.csv'
    cid_counter = 90000  # Start from high number for new entries
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['cid', 'cmpdname', 'isosmiles', 'canonicalsmiles', 'pathway'])
        
        # Write existing drugs
        for name, row in existing_drugs.items():
            writer.writerow(row)
        
        # Write GDSC matches
        for name, info in sorted(found_from_gdsc.items()):
            cid_counter += 1
            writer.writerow([cid_counter, name, info.get('isosmiles', info['canonical']), 
                           info['canonical'], 'Other'])
        
        # Write PubChem matches
        for name, info in sorted(found_from_pubchem.items()):
            writer.writerow([info['cid'], name, info['isomeric'], 
                           info['canonical'], 'Other'])
    
    # Count final
    with open(output_path) as f:
        total = sum(1 for _ in f) - 1
    
    print(f"\n=== SUMMARY ===")
    print(f"Original classification_input.csv: {len(existing_drugs)} drugs")
    print(f"+ From GDSC_drug_smiles.csv: {len(found_from_gdsc)} drugs")
    print(f"+ From PubChem API: {len(found_from_pubchem)} drugs")
    print(f"= Total expanded: {total} drugs")
    print(f"Still unresolved: {len(not_found)} drugs")
    print(f"Output: {output_path}")
    
    if not_found:
        print(f"\nUnresolved drugs:")
        for d in sorted(not_found):
            print(f"  - {d}")


if __name__ == '__main__':
    main()
