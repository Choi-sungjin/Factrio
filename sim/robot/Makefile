SRC := ../../waffle-rmx52/sim/waffle
PAYLOAD_DIR := robot_payloads

.PHONY: package

package:
	mkdir -p $(PAYLOAD_DIR)
	cp -R "$(SRC)/payloads/." "$(PAYLOAD_DIR)/"
	sed 's|@./payloads/|@./$(PAYLOAD_DIR)/|g' "$(SRC)/waffle.usda" > factrio.usda.tmp && mv factrio.usda.tmp factrio.usda
