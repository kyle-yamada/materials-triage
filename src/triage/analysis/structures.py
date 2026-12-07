"""Crystal structures from the Materials Project, for registered tools that need them."""
from ..net.client import NetClient, NetworkError
from ..screen.db_screen import MP_URLS


def structure(net: NetClient, api_key: str, mp_id: str | None = None,
              formula: str | None = None) -> tuple[object, str] | None:
    """(pymatgen Structure, the MP id used): by id, or the lowest-energy entry of a formula."""
    from pymatgen.core import Structure
    params = {"_fields": "material_id,structure,energy_above_hull", "_limit": 20}
    if mp_id:
        params["material_ids"] = mp_id
    elif formula:
        params["formula"] = formula
    else:
        return None
    try:
        r = net.get(MP_URLS["mp_summary"], params, headers={"X-API-KEY": api_key})
    except NetworkError:
        return None
    if r.status != 200:
        return None
    docs = [d for d in r.json().get("data", []) if d.get("structure")]
    if not docs:
        return None
    best = min(docs, key=lambda d: d.get("energy_above_hull") or 0.0)
    return Structure.from_dict(best["structure"]), best["material_id"]
