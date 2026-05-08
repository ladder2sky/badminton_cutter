import xml.etree.ElementTree as ET

tree = ET.parse('kdenlive_scripts/asia-2026-final-shi-shetty.kdenlive')
root = tree.getroot()

# Find all unique effect names
effect_names = set()
for effect in root.iter('effect'):
    name = effect.get('name', '')
    kdenlive_id = effect.get('kdenlive_id', '')
    effect_names.add((name, kdenlive_id))

print("=== Effect Names ===")
for n, k in sorted(effect_names):
    print(f'{n} | {k}')

print("\n=== EffectGroups ===")
for eg in root.iter('effectgroup'):
    kid = eg.get('kdenlive_id', '')
    eid = eg.get('id', '')
    print(f'effectgroup: {kid} | {eid}')

print("\n=== First Crop Effect ===")
for effect in root.iter('effect'):
    name = effect.get('name', '')
    kdenlive_id = effect.get('kdenlive_id', '')
    if 'crop' in name.lower() or 'crop' in kdenlive_id.lower():
        print(ET.tostring(effect, encoding='unicode'))
        break

print("\n=== First Transform/Affine Effect ===")
for effect in root.iter('effect'):
    name = effect.get('name', '')
    kdenlive_id = effect.get('kdenlive_id', '')
    if 'transform' in name.lower() or 'affine' in name.lower() or 'transform' in kdenlive_id.lower():
        print(ET.tostring(effect, encoding='unicode'))
        break

print("\n=== First Wipe/Dissolve Effect ===")
for effect in root.iter('effect'):
    name = effect.get('name', '')
    kdenlive_id = effect.get('kdenlive_id', '')
    if 'wipe' in name.lower() or 'dissolve' in name.lower() or 'fade' in name.lower():
        print(ET.tostring(effect, encoding='unicode'))
        break

print("\n=== Profile/Project Settings ===")
for prop in root.iter('property'):
    name = prop.get('name', '')
    text = prop.text or ''
    if 'profile' in name.lower() or 'project' in name.lower() or 'fps' in name.lower() or 'width' in name.lower() or 'height' in name.lower():
        print(f'{name} = {text}')

print("\n=== Track Info ===")
for track in root.iter('track'):
    print(f"track: {ET.tostring(track, encoding='unicode')[:200]}")
    break

print("\n=== First Clip Item ===")
for item in root.iter('clip_item'):
    print(ET.tostring(item, encoding='unicode')[:1000])
    break

# Find audio track
print("\n=== Audio Track ===")
for track in root.iter('track'):
    properties = {}
    for prop in track.findall('property'):
        properties[prop.get('name')] = prop.text
    if properties.get('type') == 'audio':
        print(ET.tostring(track, encoding='unicode'))
        break