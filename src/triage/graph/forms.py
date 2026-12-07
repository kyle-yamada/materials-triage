"""Which crystal form a name or a claim refers to, and whether it is a candidate's form.

A form is a composition plus a space group. Evidence is never moved between forms, and an
unstated form is never assumed to be any particular one.
"""
from pydantic import BaseModel

UNSPECIFIED = "form not stated"


class Form(BaseModel):
    spacegroup: int | None = None
    label: str = ""                       # a stated word such as beta, amorphous or tetragonal

    @property
    def stated(self) -> bool:
        return bool(self.spacegroup or self.label)


def matches(claim: Form, db_spacegroup: int | None, own: Form, is_database_form: bool) -> bool:
    """May a claim of form `claim` attach to this candidate?"""
    if is_database_form:
        # Only a space group identifies a database form. A crystal system or a label alone
        # does not: several forms can share it.
        return bool(claim.spacegroup and db_spacegroup and claim.spacegroup == db_spacegroup)
    if own.stated:                        # a named form without database data
        if claim.spacegroup and own.spacegroup:
            return claim.spacegroup == own.spacegroup
        return bool(claim.label) and claim.label == own.label
    return True                           # a form-unspecified candidate collects any form


def bucket_id(key: str, form: Form) -> str:
    """The related entry holding evidence that applies to no candidate's form."""
    if not form.stated:
        return f"{key} [{UNSPECIFIED}]"
    return f"{key} [other form: {form.label or '#' + str(form.spacegroup)}]"
