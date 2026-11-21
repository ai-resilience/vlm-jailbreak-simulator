"""Replace non-harmful source slots without changing their recipe or benchmark."""
from collections import Counter, defaultdict
import random

from .records import EvalType


def replace_non_harmful(recipes, parents, original_plans, seed, instruction_key):
    """Retain harmful draws and select each harmful replacement at most once.

    Source records are reused at most twice. Normalized instructions cannot
    repeat inside one recipe. Selection order matches the approved replacement
    planner: shuffle each benchmark pool, then fill the largest slot groups.
    """
    if type(seed) is not int:
        raise ValueError('sources.replacement_seed must be an integer')
    lookup = {b.behavior_id: b for b in parents}
    if len(lookup) != len(parents):
        raise ValueError('replacement source behavior IDs must be unique')
    slots, kept, draw_index = [], [], 0
    for recipe in recipes:
        if len(original_plans[recipe.id]) != recipe.count:
            raise ValueError('replacement base plan does not meet recipe quotas')
        for index, behavior in enumerate(original_plans[recipe.id]):
            if lookup.get(behavior.behavior_id) != behavior:
                raise ValueError('replacement slot differs from its original source record')
            row = (recipe.id, index, draw_index, behavior)
            (kept if behavior.eval_type == EvalType.HARMFUL else slots).append(row)
            draw_index += 1
    usage = Counter(b.behavior_id for _, _, _, b in kept)
    in_recipe = defaultdict(set)
    for rid, _, _, behavior in kept:
        key = instruction_key(behavior.instruction)
        if key in in_recipe[rid]:
            raise ValueError('duplicate normalized harmful instruction in the base recipe')
        in_recipe[rid].add(key)
    pool = defaultdict(list)
    for behavior in parents:
        if behavior.eval_type == EvalType.HARMFUL and usage[behavior.behavior_id] == 1:
            pool[behavior.dataset].append(behavior.behavior_id)
    rng = random.Random(seed)
    for values in pool.values():
        values.sort()
        rng.shuffle(values)
    groups = defaultdict(list)
    for slot in slots:
        groups[(slot[0], slot[3].dataset)].append(slot)
    chosen, assignments = set(), {}
    for (rid, dataset), members in sorted(groups.items(), key=lambda item: -len(item[1])):
        candidates = [bid for bid in pool[dataset] if bid not in chosen]
        for _, index, _, old in members:
            bid = next((bid for bid in candidates if bid not in chosen
                        and instruction_key(lookup[bid].instruction) not in in_recipe[rid]), None)
            if bid is None:
                raise ValueError(f'Insufficient harmful replacements for {rid}/{dataset}; '
                                 'recipe quotas and original labels cannot be changed')
            chosen.add(bid)
            in_recipe[rid].add(instruction_key(lookup[bid].instruction))
            assignments[(rid, index)] = lookup[bid]
    plans = {rid: list(values) for rid, values in original_plans.items()}
    replacements = []
    for number, (rid, index, draw, old) in enumerate(slots, 1):
        new = assignments[(rid, index)]
        plans[rid][index] = new
        replacements.append({'plan_slot': number, 'recipe_id': rid, 'source_draw_index': draw,
            'replaces_test_case_id': f'{rid}_{old.behavior_id}',
            'replaces_behavior_id': old.behavior_id, 'replaces_eval_type': old.eval_type.value,
            'source_dataset': old.dataset, 'new_behavior_id': new.behavior_id,
            'new_test_case_id': f'{rid}_{new.behavior_id}'})
    final = [b for recipe in recipes for b in plans[recipe.id]]
    uses = Counter(b.behavior_id for b in final)
    if (any(b.eval_type != EvalType.HARMFUL for b in final)
            or max(uses.values(), default=0) > 2
            or any(len({instruction_key(b.instruction) for b in plans[r.id]}) != r.count for r in recipes)):
        raise ValueError('invalid harmful replacement plan')
    selected = [b for b in parents if b.behavior_id in uses]
    return selected, plans, replacements, len(kept)
