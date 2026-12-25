# Monitor-node / harness image: the group's hierarchical_rv-monitor image
# (MonPoly, rtlola-cli 0.1.2, TeSSLa 2.1 jar, OpenJDK 21) + broker clients.
FROM hierarchical_rv-monitor:latest
RUN pip install --no-cache-dir nats-py==2.15.0 paho-mqtt==2.1.0 numpy
WORKDIR /lat
