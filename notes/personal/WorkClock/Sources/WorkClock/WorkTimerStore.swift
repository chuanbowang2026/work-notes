import Foundation

/// 按固定上班时间（工作日 10:00–19:00）自动计时，不需要手动开始或暂停
@MainActor
final class WorkTimerStore {
    private(set) var now: Date
    var onChange: (() -> Void)?
    var hourlyRate: Double {
        didSet {
            defaults.set(hourlyRate, forKey: Keys.hourlyRate)
            onChange?()
        }
    }

    private let defaults: UserDefaults
    private let calendar: Calendar
    private let clock: () -> Date
    private var timer: Timer?
    private var storedDay: String
    private var dailyEarnings: [String: Double]

    private enum Keys {
        static let day = "day"
        static let hourlyRate = "hourlyRate"
        static let rateVersion = "hourlyRateVersion"
        static let dailyEarnings = "dailyEarnings"
    }

    /// 默认时薪；`currentRateVersion` 用来把旧版本存下来的时薪一次性改成新默认值
    static let defaultHourlyRate: Double = 90
    private static let currentRateVersion = 2

    init(
        defaults: UserDefaults = .standard,
        calendar: Calendar = .current,
        clock: @escaping () -> Date = Date.init,
        startsTimer: Bool = true
    ) {
        self.defaults = defaults
        self.calendar = calendar
        self.clock = clock
        let launchDate = clock()
        now = launchDate
        let today = Self.dayKey(for: launchDate, calendar: calendar)
        storedDay = defaults.string(forKey: Keys.day) ?? today
        if defaults.integer(forKey: Keys.rateVersion) < Self.currentRateVersion {
            hourlyRate = Self.defaultHourlyRate
            defaults.set(Self.defaultHourlyRate, forKey: Keys.hourlyRate)
            defaults.set(Self.currentRateVersion, forKey: Keys.rateVersion)
        } else {
            hourlyRate = defaults.object(forKey: Keys.hourlyRate) as? Double ?? Self.defaultHourlyRate
        }
        dailyEarnings = (defaults.dictionary(forKey: Keys.dailyEarnings) ?? [:]).reduce(into: [:]) { result, pair in
            if let number = pair.value as? NSNumber { result[pair.key] = number.doubleValue }
        }

        rolloverIfNeeded()
        persist()
        if startsTimer {
            timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                Task { @MainActor in self?.tick() }
            }
        }
    }

    var isWorkday: Bool { WorkMetrics.isWorkday(now, calendar: calendar) }

    /// 是否处在上班时间内（工作日 10:00–19:00）
    var isRunning: Bool { isWorkday && WorkMetrics.isWithinSchedule(now, calendar: calendar) }

    var elapsed: TimeInterval {
        isWorkday ? WorkMetrics.scheduledElapsed(at: now, calendar: calendar) : 0
    }

    var targetHours: Double { isWorkday ? WorkMetrics.scheduledHours : 0 }

    var remaining: TimeInterval {
        WorkMetrics.remaining(elapsed: elapsed, targetHours: targetHours)
    }

    var earned: Double {
        WorkMetrics.earnings(elapsed: elapsed, hourlyRate: hourlyRate)
    }

    var progress: Double {
        guard targetHours > 0 else { return 0 }
        return min(1, elapsed / (targetHours * 3_600))
    }

    /// 状态文字：上班中 / 未上班 / 已下班 / 休息日
    var statusText: String {
        guard isWorkday else { return "休息日" }
        if isRunning { return "上班中" }
        return calendar.component(.hour, from: now) < WorkMetrics.workStartHour ? "未上班" : "已下班"
    }

    var menuText: String {
        isRunning ? WorkMetrics.compactClock(elapsed) : Self.currentTime.string(from: now)
    }

    var currentTimeText: String {
        Self.currentTime.string(from: now)
    }

    var currentMonthTotal: Double {
        monthlyTotal(containing: now)
    }

    var allTimeTotal: Double {
        let historical = dailyEarnings
            .filter { $0.key != storedDay }
            .values
            .reduce(0, +)
        return historical + earned
    }

    func earnings(on date: Date) -> Double {
        let key = Self.dayKey(for: date, calendar: calendar)
        return key == storedDay ? earned : dailyEarnings[key, default: 0]
    }

    func setEarnings(_ amount: Double, for date: Date) {
        let selectedDay = calendar.startOfDay(for: date)
        guard selectedDay < calendar.startOfDay(for: now) else { return }
        dailyEarnings[Self.dayKey(for: selectedDay, calendar: calendar)] = max(0, amount)
        persist()
        onChange?()
    }

    func monthlyTotal(containing date: Date) -> Double {
        let components = calendar.dateComponents([.year, .month], from: date)
        let prefix = "\(components.year ?? 0)-\(components.month ?? 0)-"
        var total = dailyEarnings
            .filter { $0.key.hasPrefix(prefix) && $0.key != storedDay }
            .values
            .reduce(0, +)
        if storedDay.hasPrefix(prefix) { total += earned }
        return total
    }

    private func tick() {
        now = clock()
        rolloverIfNeeded()
        onChange?()
    }

    /// 跨天时，把上次记录日到昨天之间的每个工作日按整天上班记账（已有记录的日期不覆盖）
    private func rolloverIfNeeded() {
        let today = Self.dayKey(for: now, calendar: calendar)
        guard today != storedDay else { return }
        let startOfToday = calendar.startOfDay(for: now)
        if var day = Self.date(fromDayKey: storedDay, calendar: calendar), day < startOfToday {
            let fullDay = WorkMetrics.earnings(elapsed: WorkMetrics.scheduledHours * 3_600, hourlyRate: hourlyRate)
            while day < startOfToday {
                let key = Self.dayKey(for: day, calendar: calendar)
                if dailyEarnings[key] == nil, WorkMetrics.isWorkday(day, calendar: calendar) {
                    dailyEarnings[key] = fullDay
                }
                guard let next = calendar.date(byAdding: .day, value: 1, to: day) else { break }
                day = next
            }
        }
        storedDay = today
        persist()
    }

    private func persist() {
        defaults.set(storedDay, forKey: Keys.day)
        defaults.set(dailyEarnings, forKey: Keys.dailyEarnings)
    }

    private static func dayKey(for date: Date, calendar: Calendar) -> String {
        let components = calendar.dateComponents([.year, .month, .day], from: date)
        return "\(components.year ?? 0)-\(components.month ?? 0)-\(components.day ?? 0)"
    }

    private static func date(fromDayKey key: String, calendar: Calendar) -> Date? {
        let parts = key.split(separator: "-").compactMap { Int($0) }
        guard parts.count == 3 else { return nil }
        return calendar.date(from: DateComponents(year: parts[0], month: parts[1], day: parts[2]))
    }

    private static let currentTime: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm"
        return formatter
    }()
}
