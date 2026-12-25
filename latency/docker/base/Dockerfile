# Runtime-verification engines for the latency runs: MonPoly (source as of 2026-08-03), rtlola-cli 0.1.2, TeSSLa 2.1.0.
FROM python:3.10-slim AS monpoly
RUN apt-get update && apt-get install -y ocaml opam build-essential m4 libgmp-dev pkg-config git
RUN opam init --disable-sandboxing -y && eval $(opam env) && opam install -y dune menhir zarith re dune-build-info
RUN git clone https://bitbucket.org/monpoly/monpoly.git /tmp/monpoly && cd /tmp/monpoly && \
    git checkout $(git rev-list -1 --before=2026-08-04T00:00:00Z HEAD) && git log -1 --format='%H %cI' > /monpoly_commit && \
    eval $(opam env) && dune build -j 4 ./src/main.exe && cp _build/default/src/main.exe /usr/local/bin/monpoly

FROM python:3.10-slim AS rtlola
RUN apt-get update && apt-get install -y build-essential curl libpcap-dev pkg-config
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
RUN /root/.cargo/bin/cargo install -j 4 rtlola-cli --version 0.1.2 --root /out || \
    /root/.cargo/bin/cargo install -j 4 rtlola-cli --version 0.1.2 --locked --root /out

FROM python:3.10-slim AS tessla
RUN apt-get update && apt-get install -y wget
RUN wget -q "https://git.tessla.io/tessla/tessla/builds/artifacts/master/raw/target/scala-3.3.1/tessla-assembly-2.1.0.jar?job=deploy" -O /tessla.jar && test $(stat -c %s /tessla.jar) -gt 1000000

FROM python:3.10-slim
RUN apt-get update && apt-get install -y default-jre-headless libgmp10 libpcap0.8 && rm -rf /var/lib/apt/lists/*
COPY --from=monpoly /usr/local/bin/monpoly /monpoly_commit /usr/local/bin/
COPY --from=rtlola /out/bin/rtlola-cli /usr/local/bin/
COPY --from=tessla /tessla.jar /usr/local/bin/tessla.jar
RUN printf '#!/bin/bash\nexec java -jar /usr/local/bin/tessla.jar "$@"\n' > /usr/local/bin/tessla && chmod +x /usr/local/bin/tessla
