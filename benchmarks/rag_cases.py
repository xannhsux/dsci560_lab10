"""Small hand-labeled smoke corpus; not a general retrieval-quality benchmark."""
CASES = [
 ('snow.txt', 'On icy and snow-covered trails, carry microspikes or crampons for traction. Trekking poles can improve balance. Turn around if avalanche conditions are unsafe.', 'What gear helps prevent slipping on frozen hiking paths?'),
 ('water.txt', 'Treat drinking water from rivers and lakes with a backpacking filter, chemical disinfectant, or boiling. Clear water can contain pathogens.', 'How do I make stream water safe to drink?'),
 ('heat.txt', 'In extreme summer heat, start before sunrise, carry extra water and electrolytes, and rest in shade. Confusion and fainting require immediate cooling and emergency help.', 'How can hikers reduce the risk of overheating?'),
 ('navigation.txt', 'Download offline topographic maps before departure. Carry a compass and a paper map as backup because phone batteries and reception can fail.', 'How should I find my way when my phone has no signal?'),
 ('lightning.txt', 'During a thunderstorm, leave exposed summits and ridgelines. Avoid isolated tall trees and seek a substantial building or enclosed vehicle.', 'Where should I go if a storm starts while I am on a mountain summit?'),
 ('blisters.txt', 'Prevent foot blisters with well-fitting broken-in boots and dry socks. Cover hot spots early with blister tape and change wet socks.', 'How can I avoid painful rubbing on my feet during a long walk?'),
 ('wildlife.txt', 'Store food in an approved bear-resistant canister where required. Keep scented items out of the sleeping area and never feed wild animals.', 'How should I store food overnight in bear country?'),
 ('leave-no-trace.txt', 'Pack out all litter and leftover food. Stay on established paths to protect fragile vegetation, and leave rocks and plants where they are.', 'How can I minimize environmental damage on a hike?'),
 ('altitude.txt', 'Ascend gradually to allow acclimatization at high elevation. Headache, nausea, and dizziness may indicate altitude sickness; descend if symptoms worsen.', 'What should I do if I get dizzy after climbing to high elevation?'),
 ('layers.txt', 'Wear a moisture-wicking base layer, an insulating fleece or down layer, and a waterproof outer shell. Adjust layers before sweating heavily.', 'What clothing system keeps me warm and dry in changing weather?'),
 ('emergency.txt', 'Leave your route and expected return time with a trusted contact. Carry a first-aid kit, whistle, headlamp, and emergency shelter.', 'How should I prepare others in case I do not return from a hike?'),
 ('permits.txt', 'Some trailheads require advance reservations or wilderness permits. Check the land management agency for entry rules, parking passes, and seasonal closures.', 'What paperwork might I need before entering a protected hiking area?'),
]

def corpus(distractors=64):
    docs = [{'filename': name, 'text': text} for name, text, _ in CASES]
    for i in range(distractors):
        docs.append({'filename': f'office-{i}.txt', 'text':
                     f'Office inventory record {i}: accounting folder {i}, printer toner, desk chairs, spreadsheet templates, and quarterly sales meeting schedules.'})
    return docs
