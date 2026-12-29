#!/usr/bin/env zsh
#
# Sets up the Python environment for this project.
# Usage, from the root of the repository:  ./setup.sh
#
# Each step is checked before the next one starts. If a step fails, the script
# says which one and stops. It is safe to run again at any time.

# The oldest Python that the versions in requirements.txt support: 3.12.
MIN_MAJOR=3
MIN_MINOR=12

VENV=".venv"
VENV_PYTHON="$VENV/bin/python"

step() { print -- "\n[$1/5] $2" }
ok()   { print -- "      OK: $1" }
fail() {
  print -u2 -- "      FAILED: $1"
  print -u2 -- "\nSetup stopped. Nothing after this step was run."
  exit 1
}

# Succeeds when the given Python is version 3.12 or a newer 3.x.
version_is_supported() {
  "$1" -c "import sys; v = sys.version_info; sys.exit(not (v[0] == $MIN_MAJOR and v[1] >= $MIN_MINOR))"
}

# Work from the folder that holds this script, wherever it is called from.
cd "${0:A:h}" || fail "could not open the project folder"

step 1 "Checking Python"
command -v python > /dev/null || fail "the 'python' command was not found. Install Python $MIN_MAJOR.$MIN_MINOR or newer."
found=$(python --version 2>&1) || fail "'python --version' did not run: $found"
version_is_supported python || fail "found $found, but this project needs Python $MIN_MAJOR.$MIN_MINOR or a newer $MIN_MAJOR.x."
ok "$found"

step 2 "Creating the virtual environment in $VENV"
if [[ -e "$VENV" ]]; then
  [[ -x "$VENV_PYTHON" ]] || fail "$VENV exists but has no working Python. Delete the $VENV folder and run this script again."
  version_is_supported "$VENV_PYTHON" || fail "$VENV uses an unsupported Python. Delete the $VENV folder and run this script again."
  ok "$VENV already exists, so it is reused ($("$VENV_PYTHON" --version))"
else
  python -m venv "$VENV" || fail "could not create $VENV. Delete the $VENV folder, if there is one, and run this script again."
  [[ -x "$VENV_PYTHON" ]] || fail "$VENV was created without a Python in it."
  ok "created $VENV"
fi

step 3 "Checking pip, the package installer"
"$VENV_PYTHON" -m pip --version || fail "pip does not run inside $VENV. Delete the $VENV folder and run this script again."
ok "pip runs"

step 4 "Installing the packages in requirements.txt"
[[ -f requirements.txt ]] || fail "requirements.txt was not found."
"$VENV_PYTHON" -m pip install --disable-pip-version-check -r requirements.txt || fail "pip could not install every package. Its message is above."
ok "packages installed"

step 5 "Checking that the packages work"
"$VENV_PYTHON" -m pip check || fail "some installed packages do not fit together. The list is above."
for module in numpy matplotlib sklearn xgboost pytest; do
  "$VENV_PYTHON" -c "import $module; print('      $module', $module.__version__)" || fail "$module is installed but does not load."
done
ok "every package loads"

print -- "\nSetup is complete. Turn the environment on in each new terminal with:"
print -- "\n    source $VENV/bin/activate\n"
