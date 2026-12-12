FROM debian:bookworm

RUN apt-get update && apt-get install -y python3 python3-pip python3-venv xterm git uuid-runtime whiptail zip python3-tk curl wget npm nodejs

ARG GetMyUsername
RUN adduser --disabled-password --gecos '' ${GetMyUsername}

WORKDIR /var/opt/omniopt

COPY ./omniopt ./omniopt
COPY ./.helpers.py ./.helpers.py
COPY ./.pareto.py ./.pareto.py
COPY ./.liveshare.py ./.liveshare.py
COPY ./.general.py ./.general.py
COPY ./.shellscript_functions.py ./.shellscript_functions.py
COPY ./.colorfunctions.py ./.colorfunctions.py
COPY ./.ax.py ./.ax.py
COPY ./.tpe.py ./.tpe.py
COPY ./.optuna_tpe.py ./.optuna_tpe.py
COPY ./.executor_backend.py ./.executor_backend.py
COPY ./.formulas.py ./.formulas.py
COPY ./.auto_optimizer.py ./.auto_optimizer.py
COPY ./.auto_meta.py ./.auto_meta.py
COPY ./requirements.txt ./requirements.txt
COPY ./test_requirements.txt ./test_requirements.txt

RUN ./omniopt --install

COPY ./.tests ./.tests
COPY ./.tools ./.tools
COPY ./.gui ./.gui
COPY ./ ./

# Pre-create the test framework venv so `python3 .tests/main` inside
# the container doesn't have to `pip install` 70+ packages at runtime.
# Use the project's own autodeps installer instead of hand-rolling
# `python3 -m venv` + `bin/pip`: it bootstraps pip on Debian/Ubuntu
# (where ensurepip may be missing or only provided by python3-venv),
# uses `--without-pip` internally, and writes the `hash_main`/`hash_test`
# cache files the test runner keys off.
RUN python3 .tests/_framework/installer.py


