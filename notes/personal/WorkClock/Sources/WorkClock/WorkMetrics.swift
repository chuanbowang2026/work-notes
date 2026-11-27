import Foundation

enum WorkMetrics {
    /// 固定上班时间：工作日 10:00 上班，19:00 下班
    static let workStartHour = 10
    static let workEndHour = 19
    static var scheduledHours: Double { Double(workEndHour - workStartHour) }

    static func remaining(elapsed: TimeInterval, targetHours: Double) -> TimeInterval {
        max(0, targetHours * 3_600 - elapsed)
    }

    static func earnings(elapsed: TimeInterval, hourlyRate: Double) -> Double {
        max(0, elapsed) / 3_600 * max(0, hourlyRate)
    }

    static func clock(_ interval: TimeInterval) -> String {
        let seconds = max(0, Int(interval))
        let hours = seconds / 3_600
        let minutes = (seconds % 3_600) / 60
        let remainder = seconds % 60
        return String(format: "%02d:%02d:%02d", hours, minutes, remainder)
    }

    static func compactClock(_ interval: TimeInterval) -> String {
        let seconds = max(0, Int(interval))
        let hours = seconds / 3_600
        let minutes = (seconds % 3_600) / 60
        return String(format: "%02d:%02d", hours, minutes)
    }

    /// 按固定上班时间，计算到 `date` 为止已工作的时长（10 点前为 0，19 点后封顶）
    static func scheduledElapsed(at date: Date, calendar: Calendar = .current) -> TimeInterval {
        guard let start = calendar.date(bySettingHour: workStartHour, minute: 0, second: 0, of: date),
              let end = calendar.date(bySettingHour: workEndHour, minute: 0, second: 0, of: date) else { return 0 }
        return min(max(0, date.timeIntervalSince(start)), end.timeIntervalSince(start))
    }

    /// `date` 是否处在上班时间内（10:00 ≤ date < 19:00）
    static func isWithinSchedule(_ date: Date, calendar: Calendar = .current) -> Bool {
        let hour = calendar.component(.hour, from: date)
        return hour >= workStartHour && hour < workEndHour
    }

    /// 周一到周五算工作日
    static func isWorkday(_ date: Date, calendar: Calendar = .current) -> Bool {
        !calendar.isDateInWeekend(date)
    }
}
