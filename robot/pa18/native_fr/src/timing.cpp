#include <json-c/json.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

std::string utc(int64_t ns) {
    const std::time_t seconds = ns / 1000000000;
    std::tm value{};
    gmtime_r(&seconds, &value);
    std::ostringstream out;
    out << std::put_time(&value, "%Y-%m-%dT%H:%M:%S") << '.'
        << std::setw(9) << std::setfill('0') << ns % 1000000000 << 'Z';
    return out.str();
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::filesystem::path dir(argv[1]);
    using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
    Json result(json_object_from_file((dir/"result.json").c_str()), json_object_put);
    if (!result) return 1;
    const std::pair<const char*,const char*> fields[] = {
        {"input_epoch_ns","input"}, {"dispatch_epoch_ns","dispatch"},
        {"scheduled_start_epoch_ns","scheduled_start"}, {"scheduled_stop_epoch_ns","scheduled_stop"},
        {"first_motion_epoch_ns","measured_start"}, {"stable_stop_epoch_ns","measured_stop"},
        {"stop_confirmed_epoch_ns","stop_confirmed"}, {"raw_stable_stop_epoch_ns","raw_stable_stop"},
        {"action_terminal_epoch_ns","action_terminal"}, {"cancel_terminal_epoch_ns","cancel_terminal"}
    };
    using Event = std::pair<int64_t,std::string>;
    std::vector<Event> events;
    for (const auto& [key,name] : fields) {
        json_object* value = nullptr;
        if (json_object_object_get_ex(result.get(),key,&value) && json_object_is_type(value,json_type_int))
            events.emplace_back(json_object_get_int64(value),name);
    }
    std::sort(events.begin(),events.end());
    std::ofstream csv(dir/"timing.csv");
    csv << "event,unix_ns,utc\n";
    for (const auto& [ns,name] : events) {
        csv << name << ',' << ns << ',' << utc(ns) << '\n';
        if (name == "scheduled_start" || name == "scheduled_stop" || name == "measured_start" || name == "measured_stop")
            std::cout << name << "  " << utc(ns) << '\n';
    }
    csv.close();
    return csv ? 0 : 1;
}
