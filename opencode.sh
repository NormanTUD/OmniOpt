o () {
	local image="${OPENCODE_IMAGE:-opencode-sandbox:latest}" 
	local image_version="${OPENCODE_IMAGE_VERSION:-6}" 
	local base="${OPENCODE_BASE_IMAGE:-ghcr.io/anomalyco/opencode:latest}" 
	local packages="${OPENCODE_PACKAGES-git bash curl python3 py3-pip py3-virtualenv py3-setuptools py3-wheel uv perl perl-utils perl-app-cpanminus build-base python3-dev libffi-dev openssl-dev sqlite-dev readline-dev zlib-dev bzip2-dev xz-dev ncurses-dev chromium firefox ttf-dejavu fontconfig}" 
	local cpus="${OPENCODE_CPUS:-2}" 
	local memory="${OPENCODE_MEMORY:-4g}" 
	local pids="${OPENCODE_PIDS:-1024}" 
	local tmp_size="${OPENCODE_TMP_SIZE:-512m}" 
	local shm_size="${OPENCODE_SHM_SIZE:-1g}" 
	local network="${OPENCODE_NETWORK:-bridge}" 
	local uid gid host_home host_config host_data host_state guest_home workdir
	uid=$(id -u)  || return 1
	gid=$(id -g)  || return 1
	host_home="${HOME:-}" 
	if [[ -z "$host_home" ]] && command -v getent > /dev/null 2>&1
	then
		host_home=$(getent passwd "$uid" 2>/dev/null | cut -d: -f6) 
	fi
	host_config="${host_home}/.config/opencode" 
	host_data="${host_home}/.local/share/opencode" 
	host_state="${host_home}/.local/state/opencode" 
	guest_home="${OPENCODE_HOME_DIR:-${host_home}/.local/share/opencode-docker/home}" 
	workdir="${PWD:-$(pwd)}" 
	local registry="${base%%/*}" 
	local action=run 
	case "${1:-}" in
		(--help) cat <<'HELP'
o - opencode in einer Docker-Sandbox

Verwendung:
  o [opencode-Argumente...]   opencode im aktuellen Ordner starten
  o --continue                an opencode weiterreichen
  o session list              an opencode weiterreichen
  o -- [Argumente...]         erzwingt Weitergabe an opencode
  o --build [Argumente...]    Image bauen, falls es fehlt (ohne Args: nur bauen)
  o --rebuild [Argumente...]  Image zwingend neu bauen (ohne Args: nur bauen)
  o --shell [Argumente...]    Bash-Shell in der Sandbox oeffnen
  o --check                   Voraussetzungen pruefen und Hinweise anzeigen
  o --image                   lokalen Image-Namen anzeigen
  o --clean                   lokales Image loeschen
  o --help                    diese Hilfe

Alles ausser den oben genannten Optionen wird unveraendert an opencode
weitergegeben. Fuer die opencode-eigene Hilfe: o -- --help

Sicherheit und Limits:
  - nur der aktuelle Ordner ist als /workspace les- und schreibbar gemountet
  - ~/.config/opencode -> /home/opencode/.config/opencode (rw)
  - ~/.local/share/opencode -> /home/opencode/.local/share/opencode (rw)
  - ~/.local/state/opencode -> /home/opencode/.local/state/opencode (rw)
  - ~/.opencode ist nur die Host-Installation und wird nicht gemountet
  - /home/opencode ist ein eigenes, persistentes Home unter
    ~/.local/share/opencode-docker/home (nicht dein normales Home)
  - /tmp ist ein fluechtiges tmpfs-Dateisystem
  - Python 3, pip, venv, uv und Perl inkl. cpan/cpanm sind vorinstalliert;
    ~/.local/bin und ~/.local/lib/perl5 sind eingebunden
  - Chromium und Firefox inkl. Fonts sind installiert; Chromium laeuft
    ohne eigenen Sandbox-Start, weil der Container die Sandbox ist
  - Root-Dateisystem ist read-only, alle Capabilities sind entfernt
  - CPU, RAM und Prozessanzahl sind begrenzt; der Container laeuft als
    deine UID/GID, damit neue Dateien dir gehoeren
  - Veraltete/ungueltige Registry-Zugangsdaten (z.B. ghcr.io) blockieren
    den Build oeffentlicher Basisimages nicht: o versucht dann automatisch
    einen anonymen Build, ohne deine Docker-Config zu veraendern

Anpassbar per Umgebungsvariable:
  OPENCODE_IMAGE          lokaler Image-Name    (opencode-sandbox:latest)
  OPENCODE_BASE_IMAGE     offizielles Basisimage (ghcr.io/anomalyco/opencode:latest)
  OPENCODE_PACKAGES       apk-Pakete (git bash python3 py3-pip uv perl ...)
  OPENCODE_HOME_DIR       eigenes Container-Home
                          (Default: ~/.local/share/opencode-docker/home)
  OPENCODE_CPUS           2
  OPENCODE_MEMORY         4g
  OPENCODE_PIDS           1024
  OPENCODE_TMP_SIZE       512m
  OPENCODE_SHM_SIZE       1g
  OPENCODE_NETWORK        bridge
  DOCKER_CONFIG           Docker-Config-Verzeichnis (wird respektiert)
HELP
			return 0 ;;
		(--check) action=check 
			shift ;;
		(--build) action=build 
			shift ;;
		(--rebuild) action=rebuild 
			shift ;;
		(--clean) action=clean 
			shift ;;
		(--image) printf '%s\n' "$image"
			return 0 ;;
		(--shell) action=shell 
			shift ;;
		(--) shift ;;
	esac
	if [[ "$action" == check ]]
	then
		local failed=0 
		printf 'Pruefe Voraussetzungen fuer die opencode-Docker-Sandbox:\n\n'
		if command -v docker > /dev/null 2>&1
		then
			printf '  [OK]    %s\n' "$(docker --version 2>/dev/null)"
		else
			printf '  [FEHLT] docker\n'
			printf '          Debian/Ubuntu: sudo apt-get update && sudo apt-get install -y docker.io\n'
			printf '          Fedora:        sudo dnf install -y docker\n'
			printf '          Arch:          sudo pacman -S --needed docker\n'
			printf '          Oder:          https://docs.docker.com/engine/install/\n'
			failed=1 
		fi
		if command -v docker > /dev/null 2>&1
		then
			if docker info > /dev/null 2>&1
			then
				printf '  [OK]    Docker-Daemon erreichbar\n'
			else
				printf '  [FEHLT] Docker-Daemon nicht erreichbar\n'
				printf '          Starten: sudo systemctl enable --now docker\n'
				if [[ -n "${USER:-}" ]]
				then
					printf '          Rechte:  sudo usermod -aG docker "%s" && newgrp docker\n' "$USER"
				else
					printf '          Rechte:  sudo usermod -aG docker "$USER" && newgrp docker\n'
				fi
				failed=1 
			fi
		fi
		local cmd
		for cmd in bash id mktemp
		do
			if command -v "$cmd" > /dev/null 2>&1
			then
				printf '  [OK]    %s\n' "$cmd"
			else
				printf '  [FEHLT] %s\n' "$cmd"
				failed=1 
			fi
		done
		if command -v git > /dev/null 2>&1
		then
			printf '  [OK]    git auf dem Host (optional, fuer Commit-Identitaet)\n'
		else
			printf '  [INFO]  git auf dem Host fehlt (nicht notwendig; im Container ist git installiert)\n'
		fi
		if command -v opencode > /dev/null 2>&1
		then
			printf '  [INFO]  opencode auf dem Host vorhanden (nicht notwendig; laeuft im Container)\n'
		else
			printf '  [INFO]  opencode auf dem Host fehlt (nicht notwendig; laeuft im Container)\n'
		fi
		if command -v docker > /dev/null 2>&1 && docker info > /dev/null 2>&1
		then
			if docker image inspect "$image" > /dev/null 2>&1
			then
				printf '  [OK]    Image %s vorhanden\n' "$image"
				local oc_version
				if oc_version=$(docker run --rm --network none --entrypoint opencode "$image" --version 2>/dev/null) 
				then
					oc_version=${oc_version%%$'\n'*} 
					printf '  [OK]    opencode im Image lauffaehig (%s)\n' "$oc_version"
				else
					printf '  [FEHLT] opencode im Image nicht lauffaehig\n'
					printf '          Image neu bauen: o --rebuild\n'
					failed=1 
				fi
				local have_version
				have_version=$(docker image inspect --format '{{ index .Config.Labels "opencode.sandbox.version" }}' "$image" 2>/dev/null) 
				if [[ "$have_version" == "$image_version" ]]
				then
					printf '  [OK]    Image-Version %s\n' "$image_version"
				else
					printf '  [INFO]  Image veraltet (wird beim naechsten o automatisch neu gebaut)\n'
				fi
				if docker run --rm --network none --entrypoint sh "$image" -c 'command -v python3 >/dev/null && command -v uv >/dev/null && command -v perl >/dev/null && command -v cpanm >/dev/null && [ -x /usr/bin/chromium ] && [ -x /usr/bin/firefox ]' > /dev/null 2>&1
				then
					printf '  [OK]    python3, uv, perl, cpanm, chromium und firefox im Image\n'
				else
					printf '  [INFO]  Sprachen/Browser fehlen im Image; neu bauen: o --rebuild\n'
				fi
			else
				printf '  [INFO]  Image %s noch nicht gebaut (wird beim ersten o automatisch gebaut)\n' "$image"
			fi
			if ! docker manifest inspect "$base" > /dev/null 2>&1
			then
				local t
				if t=$(mktemp -d 2>/dev/null) 
				then
					printf '{}\n' > "$t/config.json"
					if DOCKER_CONFIG="$t" docker manifest inspect "$base" > /dev/null 2>&1
					then
						printf '  [INFO]  Zugangsdaten fuer %s werden abgelehnt (veraltet/ungueltig)\n' "$registry"
						printf '          o baut automatisch anonym; dauerhaft: docker logout %s\n' "$registry"
					fi
					rm -rf "$t"
				fi
			fi
		fi
		if [[ "$failed" -eq 0 ]]
		then
			printf '\nAlles Notwendige ist vorhanden. Start: o\n'
			return 0
		fi
		printf '\nBitte die Punkte mit [FEHLT] beheben.\n'
		return 1
	fi
	if ! command -v docker > /dev/null 2>&1
	then
		printf 'o: docker wurde nicht gefunden.\n'
		printf '   Debian/Ubuntu: sudo apt-get update && sudo apt-get install -y docker.io\n'
		printf '   Fedora:        sudo dnf install -y docker\n'
		printf '   Arch:          sudo pacman -S --needed docker\n'
		printf '   Oder:          https://docs.docker.com/engine/install/\n'
		return 127
	fi
	if ! docker info > /dev/null 2>&1
	then
		printf 'o: Docker-Daemon ist nicht erreichbar.\n'
		printf '   Starten: sudo systemctl enable --now docker\n'
		if [[ -n "${USER:-}" ]]
		then
			printf '   Rechte:  sudo usermod -aG docker "%s" && newgrp docker\n' "$USER"
		else
			printf '   Rechte:  sudo usermod -aG docker "$USER" && newgrp docker\n'
		fi
		return 1
	fi
	if [[ "$action" == clean ]]
	then
		docker image rm -f "$image" || return 1
		return 0
	fi
	local has_image=0 
	docker image inspect "$image" > /dev/null 2>&1 && has_image=1 
	if [[ "$has_image" -eq 1 ]]
	then
		local have_version
		have_version=$(docker image inspect --format '{{ index .Config.Labels "opencode.sandbox.version" }}' "$image" 2>/dev/null) 
		[[ "$have_version" != "$image_version" ]] && has_image=0 
	fi
	if [[ "$action" == build && "$has_image" -eq 1 ]]
	then
		printf 'o: Image %s existiert bereits (neu bauen mit: o --rebuild).\n' "$image" >&2
	fi
	if [[ "$has_image" -eq 0 || "$action" == rebuild ]]
	then
		local ctx
		ctx=$(mktemp -d)  || return 1
		local build_docker_config="${DOCKER_CONFIG:-${host_home}/.docker}" 
		local clean_config="" 
		if ! docker manifest inspect "$base" > /dev/null 2>&1
		then
			clean_config=$(mktemp -d)  || {
				rm -rf "$ctx"
				return 1
			}
			printf '{}\n' > "$clean_config/config.json"
			if DOCKER_CONFIG="$clean_config" docker manifest inspect "$base" > /dev/null 2>&1
			then
				printf 'o: Zugangsdaten fuer %s werden abgelehnt (veraltet/ungueltig).\n' "$registry" >&2
				printf 'o: nutze anonymen Pull; deine Docker-Config bleibt unveraendert.\n' >&2
				printf 'o: dauerhaft beheben mit: docker logout %s\n' "$registry" >&2
				build_docker_config="$clean_config" 
			else
				rm -rf "$clean_config"
				clean_config="" 
			fi
		fi
		cat > "$ctx/Dockerfile" <<'DOCKERFILE'
ARG OPENCODE_BASE_IMAGE=ghcr.io/anomalyco/opencode:latest
FROM ${OPENCODE_BASE_IMAGE}
ARG OPENCODE_PACKAGES="git bash"
ARG OPENCODE_IMAGE_VERSION=6
LABEL opencode.sandbox.version=$OPENCODE_IMAGE_VERSION
RUN if [ -n "$OPENCODE_PACKAGES" ]; then apk add --no-cache $OPENCODE_PACKAGES; fi
RUN command -v uv >/dev/null 2>&1 || apk add --no-cache uv
RUN printf '#!/bin/sh\nexec /usr/bin/chromium --no-sandbox --disable-dev-shm-usage "$@"\n' > /usr/local/bin/chromium \
    && chmod +x /usr/local/bin/chromium \
    && ln -sf /usr/local/bin/chromium /usr/local/bin/chromium-browser \
    && ln -sf /usr/local/bin/chromium /usr/local/bin/chrome \
    && ln -sf /usr/local/bin/chromium /usr/local/bin/google-chrome
RUN rm -f /usr/lib/python3*/EXTERNALLY-MANAGED
RUN mkdir -p /workspace /home/opencode
ENV SHELL=/bin/bash
ENV PATH=/home/opencode/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
WORKDIR /workspace
DOCKERFILE
		local -a bargs=(build --tag "$image" --file "$ctx/Dockerfile" --build-arg "OPENCODE_BASE_IMAGE=$base" --build-arg "OPENCODE_PACKAGES=$packages" --build-arg "OPENCODE_IMAGE_VERSION=$image_version") 
		[[ "$action" == rebuild ]] && bargs+=(--pull --no-cache) 
		printf 'o: baue Image %s (Basis: %s) ...\n' "$image" "$base" >&2
		if ! DOCKER_CONFIG="$build_docker_config" docker "${bargs[@]}" "$ctx"
		then
			[[ -n "$clean_config" ]] && rm -rf "$clean_config"
			rm -rf "$ctx"
			printf 'o: Image-Build fehlgeschlagen.\n' >&2
			printf '   Pruefe die Internetverbindung zu %s und ob die apk-Pakete existieren.\n' "$registry" >&2
			printf '   Bei Auth-Fehlern: docker logout %s (oder OPENCODE_BASE_IMAGE anpassen).\n' "$registry" >&2
			printf '   Ohne Zusatzpakete: OPENCODE_PACKAGES="" o --rebuild\n' >&2
			return 1
		fi
		[[ -n "$clean_config" ]] && rm -rf "$clean_config"
		rm -rf "$ctx"
		has_image=1 
	fi
	if [[ "$action" == build || "$action" == rebuild ]]
	then
		[[ $# -eq 0 ]] && return 0
		action=run 
	fi
	if [[ "$workdir" == "/" ]]
	then
		printf 'o: bitte nicht direkt aus / starten (der ganze Root wuerde gemountet).\n' >&2
		return 1
	fi
	if [[ -z "$host_home" ]]
	then
		printf 'o: HOME konnte nicht ermittelt werden.\n' >&2
		printf '   Bitte HOME setzen oder getent installieren (z.B. libc-bin).\n' >&2
		return 1
	fi
	if ! mkdir -p -p "$host_config" "$host_data" "$host_state" "$guest_home/.config/opencode" "$guest_home/.local/share/opencode" "$guest_home/.local/state/opencode" "$guest_home/.cache"
	then
		printf 'o: Konfigurations-, State- oder Home-Ordner konnten nicht angelegt werden.\n' >&2
		return 1
	fi
	local -a run_args=(run --rm --init --interactive --user "$uid:$gid" --read-only --cap-drop ALL --security-opt no-new-privileges:true --pids-limit "$pids" --memory "$memory" --memory-swap "$memory" --cpus "$cpus" --ulimit core=0:0 --ulimit nofile=4096:8192 --shm-size "$shm_size" --network "$network" --hostname opencode-sandbox --tmpfs "/tmp:rw,exec,nosuid,nodev,size=$tmp_size,mode=1777" --volume "$workdir:/workspace:rw" --volume "$guest_home:/home/opencode:rw" --volume "$host_config:/home/opencode/.config/opencode:rw" --volume "$host_data:/home/opencode/.local/share/opencode:rw" --volume "$host_state:/home/opencode/.local/state/opencode:rw" --workdir /workspace --env HOME=/home/opencode --env TMPDIR=/tmp --env SHELL=/bin/bash --env PATH=/home/opencode/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin --env CHROME_BIN=/usr/local/bin/chromium --env PUPPETEER_EXECUTABLE_PATH=/usr/local/bin/chromium --env FIREFOX_BIN=/usr/bin/firefox --env PYTHONUSERBASE=/home/opencode/.local --env PERL_MM_OPT=INSTALL_BASE=/home/opencode/.local --env "PERL_MB_OPT=--install_base /home/opencode/.local" --env PERL5LIB=/home/opencode/.local/lib/perl5 --env XDG_CONFIG_HOME=/home/opencode/.config --env XDG_DATA_HOME=/home/opencode/.local/share --env XDG_CACHE_HOME=/home/opencode/.cache --env XDG_STATE_HOME=/home/opencode/.local/state --env MOZ_DISABLE_CONTENT_SANDBOX=1 --env MOZ_DISABLE_GMP_SANDBOX=1 --env MOZ_DISABLE_GPU_SANDBOX=1 --env MOZ_DISABLE_RDD_SANDBOX=1 --env MOZ_DISABLE_SOCKET_PROCESS_SANDBOX=1 --env MOZ_DISABLE_UTILITY_SANDBOX=1 --env MOZ_CRASHREPORTER_DISABLE=1 --env GIT_CONFIG_COUNT=1 --env GIT_CONFIG_KEY_0=safe.directory --env GIT_CONFIG_VALUE_0=/workspace) 
	[[ -t 0 && -t 1 ]] && run_args+=(--tty) 
	[[ -n "${TERM:-}" ]] && run_args+=(--env "TERM=$TERM") 
	[[ -n "${COLORTERM:-}" ]] && run_args+=(--env "COLORTERM=$COLORTERM") 
	[[ -n "${TZ:-}" ]] && run_args+=(--env "TZ=$TZ") 
	local git_name git_email
	if command -v git > /dev/null 2>&1
	then
		git_name=$(git -C "$workdir" config user.name 2>/dev/null || true) 
		git_email=$(git -C "$workdir" config user.email 2>/dev/null || true) 
	fi
	[[ -n "$git_name" ]] && run_args+=(--env "GIT_AUTHOR_NAME=$git_name" --env "GIT_COMMITTER_NAME=$git_name") 
	[[ -n "$git_email" ]] && run_args+=(--env "GIT_AUTHOR_EMAIL=$git_email" --env "GIT_COMMITTER_EMAIL=$git_email") 
	if [[ "$action" == shell ]]
	then
		if [[ $# -gt 0 ]]
		then
			docker "${run_args[@]}" --entrypoint /bin/bash "$image" "$@"
		else
			docker "${run_args[@]}" --entrypoint /bin/bash "$image" -l
		fi
		return
	fi
	docker "${run_args[@]}" "$image" "$@"
}
