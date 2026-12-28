"""Mistakes that whoever types a command can fix. The command line shows their message and no trace."""


class UserError(  Exception  ):
    pass


class UnknownNameError(UserError, LookupError):
    """There is no experiment, run or component with that name."""


class ConfigError(UserError, ValueError):
    """Settings that are missing or say something impossible."""
