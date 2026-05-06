import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CyberDefenseEnv(gym.Env):
    def __init__(self, num_hosts=7, max_steps=200):
        super().__init__()

        self.num_hosts = num_hosts
        self.max_steps = max_steps
        # comprimised
        # vulnerability
        # patched
        # isolated
        # sensetive_data
        # alert_level
        self.features_per_host = 6

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.num_hosts * self.features_per_host,),
            dtype=np.float32,
        )

        # do nothing
        # scan host (1-n)
        # patch host (n+1-2n)
        # isolate host (2n+1-3n)
        # restore host (3n+1-4n)
        # unisolate host (4n+1-5n)
        self.action_space = spaces.Discrete(1 + 5 * self.num_hosts)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0
        self.data_exfiltrated = False

        self.compromised = np.zeros(self.num_hosts, dtype=np.float32)
        self.known_compromised = np.zeros(self.num_hosts, dtype=np.float32)
        # node vulnerability starts betwen 0.2 and 1.0
        self.vulnerability = self.np_random.uniform(
            low=0.2,
            high=1.0,
            size=self.num_hosts,
        ).astype(np.float32)
        self.patched = np.zeros(self.num_hosts, dtype=np.float32)
        self.isolated = np.zeros(self.num_hosts, dtype=np.float32)
        self.sensitive_data = np.zeros(self.num_hosts, dtype=np.float32)
        self.sensitive_host = self.num_hosts - 1
        self.sensitive_data[self.sensitive_host] = 1.0
        self.alert_level = np.zeros(self.num_hosts, dtype=np.float32)

        # node connectivity
        self.connections = self._generate_random_connections()

        return self._get_obs(), {}
    
    def _generate_random_connections(self):
        connections = [[] for _ in range(self.num_hosts)]

        sensitive_host = self.sensitive_host
        normal_hosts = [h for h in range(self.num_hosts) if h != sensitive_host]

        # sensitive host is connected to one node
        sensitive_neighbor = int(self.np_random.choice(normal_hosts))
        connections[sensitive_host].append(sensitive_neighbor)
        connections[sensitive_neighbor].append(sensitive_host)

        # other nodes get between 1-max_connections connections
        max_connections = max(2, round(np.sqrt(self.num_hosts)))

        for host in normal_hosts:
            target_num_connections = int(
                self.np_random.integers(
                    low=1,
                    high=min(max_connections, self.num_hosts - 1) + 1
                )
            )

            while len(connections[host]) < target_num_connections:
                possible_neighbors = [
                    h for h in normal_hosts if h != host
                    and h not in connections[host]
                    and len(connections[h]) < max_connections
                ]

                if not possible_neighbors:
                    break

                neighbor = int(self.np_random.choice(possible_neighbors))

                connections[host].append(neighbor)
                connections[neighbor].append(host)

        connections = [sorted(list(set(neighbors))) for neighbors in connections]
        return connections

    def step(self, action):
        self.step_count += 1
        old_compromised_count = np.sum(self.compromised)

        reward = 0.0
        reward += self._apply_defender_action(action)
        self._attacker_step()

        new_compromised_count = np.sum(self.compromised)

        # positive reward for restoring host and negative for new compromised hosts
        if new_compromised_count > old_compromised_count:
            reward -= 10.0 * (new_compromised_count - old_compromised_count)
        elif new_compromised_count < old_compromised_count:
            reward += 10.0 * (old_compromised_count - new_compromised_count)

        # negative reward for host that remain compromised
        reward -= 1.0 * new_compromised_count

        # penalty for isolating nodes that are not compromised
        uncompromised_isolated_count = np.sum(
            (self.isolated == 1) & (self.compromised == 0)
        )
        reward -= 1.0 * uncompromised_isolated_count

        # extra penalty for leaving sensitive data host isolated if uncompromised
        if self.isolated[self.sensitive_host] == 1 and self.compromised[self.sensitive_host] == 0:
            reward -= 3.0

        # large negative reward if sensitive data is exfiltrated
        if self.data_exfiltrated:
            reward -= 100.0

        # action cost
        reward -= 0.2

        terminated = self.data_exfiltrated
        truncated = self.step_count >= self.max_steps

        info = {
            "compromised_hosts": int(new_compromised_count),
            "data_exfiltrated": self.data_exfiltrated,
        }

        return self._get_obs(), float(reward), terminated, truncated, info

    def _apply_defender_action(self, action):
        reward = 0.0

        # do nothing
        if action == 0:
            return reward

        host = (action - 1) % self.num_hosts
        action_type = (action - 1) // self.num_hosts

        # scan host
        if action_type == 0:
            if self.compromised[host] == 1:
                self.alert_level[host] = 1.0

                # if comprmised host is found add it to the known compromised hosts
                if self.known_compromised[host] == 0:
                    self.known_compromised[host] = 1.0
                    reward += 5.0
                else:
                    reward -= 0.2
            else:
                self.alert_level[host] = max(self.alert_level[host], 0.2)
                reward -= 0.2

        # patch host
        elif action_type == 1:
            if self.patched[host] == 0:
                self.patched[host] = 1.0
                # reward for patching vulnerable host
                if self.vulnerability[host] > 0.7:
                    reward += 1.0
                self.vulnerability[host] *= 0.2
                # patching operational costs
                reward -= 0.5
                # bonus reward for patching sensitive data host
                if self.sensitive_data[host] == 1:
                    reward += 1.0
            else:
                reward -= 1.0

        # isolate host
        elif action_type == 2:
            if self.isolated[host] == 0:
                self.isolated[host] = 1.0

                if self.known_compromised[host] == 1:
                    reward += 5.0
                elif self.alert_level[host] > 0.7:
                    reward += 1.0
                else:
                    reward -= 2.0

                # extra penalty for isolating sensitive data host if uncompromised
                if host == self.sensitive_host and self.known_compromised[host] == 0:
                    reward -= 6.0
            else:
                reward -= 1.0

        # restore host
        elif action_type == 3:
            if self.known_compromised[host] == 1:
                self.known_compromised[host] = 0.0
                self.alert_level[host] = 0.0

                if self.compromised[host] == 1:
                    self.compromised[host] = 0.0
                    reward += 10.0
                else:
                    reward -= 1.0
            else:
                reward -= 1.0

        # unisolate host
        elif action_type == 4:
            if self.isolated[host] == 1:
                self.isolated[host] = 0.0

                if self.compromised[host] == 1:
                    reward -= 5.0
                else:
                    reward += 1.0
            else:
                reward -= 1.0

        return reward

    def _attacker_step(self):
        self.alert_level *= 0.95

        # find non isolated hosts
        non_isolated_hosts = np.where(self.isolated == 0)[0]
        if len(non_isolated_hosts) == 0:
            return

        # find compromised hosts that are not isolated
        compromised_hosts = np.where(
            (self.compromised == 1) & (self.isolated == 0)
        )[0]

        if len(compromised_hosts) == 0:
            sensitive_neighbors = self.connections[self.sensitive_host]
            # inital targets cannot be sensitive data or connected to it
            possible_initial_targets = [
                h for h in range(self.num_hosts) if h != self.sensitive_host
                and h not in sensitive_neighbors
            ]

            # fallback if no possible initial targets
            if not possible_initial_targets:
                possible_initial_targets = [
                    h for h in range(self.num_hosts) if h != self.sensitive_host
                ]

            target = int(self.np_random.choice(possible_initial_targets))
            attack_prob = 0.3 * self.vulnerability[target]

            if self.np_random.random() < attack_prob:
                self.compromised[target] = 1.0
                self.alert_level[target] = max(self.alert_level[target], 0.7)

        else:
            possible_targets = []

            for compromised_host in compromised_hosts:
                neighbors = self.connections[int(compromised_host)]

                for neighbor in neighbors:
                    if (
                        self.isolated[neighbor] == 0
                        and self.compromised[neighbor] == 0
                    ):
                        possible_targets.append(neighbor)

            possible_targets = list(set(possible_targets))

            if possible_targets:
                target = int(self.np_random.choice(possible_targets))
                attack_prob = 0.2 * self.vulnerability[target]

                if self.np_random.random() < attack_prob:
                    self.compromised[target] = 1.0
                    self.alert_level[target] = max(self.alert_level[target], 0.7)

            # check if sensitive data host is compromised
            if self.compromised[self.sensitive_host] == 1 and self.isolated[self.sensitive_host] == 0:
                if self.np_random.random() < 0.2:
                    self.data_exfiltrated = True

    def _apply_attacker_action(self, action):
        reward = 0.0

        # do nothing
        if action == 0:
            reward -= 0.1
            return reward

        # attempt to attack a host
        if 1 <= action <= self.num_hosts:
            target = action - 1

            if self.isolated[target] == 1:
                reward -= 2.0
                return reward
            
            if self.compromised[target] == 1:
                reward -= 1.0
                return reward

            active_compromised_hosts = np.where(
                (self.compromised == 1) & (self.isolated == 0)
            )[0]

            # initial access
            if len(active_compromised_hosts) == 0:
                sensitive_neighbors = self.connections[self.sensitive_host]

                # inital targets cannot be sensitive data or connected to it
                if target == self.sensitive_host or target in sensitive_neighbors:
                    reward -= 2.0
                    return reward

                attack_prob = 0.3 * self.vulnerability[target]

            # lateral movement
            else:
                valid_lateral_target = False

                for compromised_host in active_compromised_hosts:
                    if target in self.connections[int(compromised_host)]:
                        valid_lateral_target = True
                        break

                if not valid_lateral_target:
                    reward -= 2.0
                    return reward

                attack_prob = 0.2 * self.vulnerability[target]

            # attempt to compromised node
            if self.np_random.random() < attack_prob:
                self.compromised[target] = 1.0
                self.alert_level[target] = max(self.alert_level[target], 0.7)

                reward += 10.0

                if target == self.sensitive_host:
                    reward += 60.0
            else:
                reward -= 0.5

            return reward

        # attempt to exfiltrate
        if action == self.num_hosts + 1:

            if self.compromised[self.sensitive_host] == 1 and self.isolated[self.sensitive_host] == 0:
                if self.np_random.random() < 0.8:
                    self.data_exfiltrated = True
                    reward += 200.0
                else:
                    reward -= 1.0
            else:
                reward -= 5.0

            return reward

        return reward

    def _get_obs(self):
        host_features = np.stack(
            [
                self.known_compromised,
                self.vulnerability,
                self.patched,
                self.isolated,
                self.sensitive_data,
                self.alert_level,
            ],
            axis=1,
        )

        return host_features.flatten().astype(np.float32)
    
    def _get_attacker_obs(self):
        host_features = np.stack(
            [
                self.compromised,
                self.vulnerability,
                self.patched,
                self.isolated,
                self.sensitive_data,
                np.zeros(self.num_hosts, dtype=np.float32),
            ],
            axis=1,
        )

        return host_features.flatten().astype(np.float32)
    
    def print_connections(self):
        print("Network connections:")

        for host, neighbors in enumerate(self.connections):
            if host == self.sensitive_host:
                label = "sensitive data host"
            else:
                label = "normal host"

            print(f"Host {host} ({label}) -> {neighbors}\n")