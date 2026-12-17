VALID_ROLES = frozenset({
    "client",
    "support",
    "functional",
    "developer",
})


def valid_identity(value):

    return (
        isinstance(value, str)
        and bool(value.strip())
        and value == value.strip()
    )


def can_view_technical(
    role,
    user=None,
    assigned_to=None
):
    """
    Permit restricted repair information only
    to the developer assigned to the ticket.
    """

    if role != "developer":
        return False

    if not valid_identity(user):
        return False

    if not valid_identity(assigned_to):
        return False

    return user == assigned_to


def validate_role(role):

    if role not in VALID_ROLES:

        raise ValueError(
            "Unsupported viewer role."
        )
