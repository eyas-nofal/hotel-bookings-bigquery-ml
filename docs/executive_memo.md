# Executive Memo — Hotel Booking Machine Learning Models

- **To:** Revenue Manager
- **From:** Eyas Nofal
- **Subject:** What Our Booking Models Can and Cannot Do

---

## 1. Cancellations

Our cancellation model is useful for identifying bookings that are very likely to be cancelled, but it is not reliable for catching every cancellation. On the held-out test set, its accuracy is **74.82%** and its precision is **99.48%**, meaning that when it flags a booking as likely to cancel, it is almost always right. However, its recall is only **32.20%**, so it misses many actual cancellations — especially among **No Deposit** bookings.

I recommend using a decision threshold of **0.7**, because it achieved the lowest estimated business cost at **€597,600** (compared to €607,600 at the default 0.5 threshold and €1,231,000 at 0.3). A *threshold* is simply the minimum predicted probability required before the hotel treats a booking as likely to cancel. At 0.7, we keep overbooked guests without a room down to just **16** (at €200 each) while balancing empty rooms (at €100 each).

Finally, the external consultant's model achieved **100% accuracy**, but it is completely unusable in practice because it relied on columns like `reservation_status` — information that is only recorded *after* a guest cancels or checks out, not on the day a booking is made.

---

## 2. Room Prices (ADR)

On average, our baseline linear price model misses the actual room rate by **€22.29** per night (*Mean Absolute Error*). It explains **57.55%** of the variation in room prices ($R^2 = 0.5755$) and beats both naive benchmarks (global average: €35.66; hotel-and-month average: €26.51).

However, the baseline model struggles most with **Resort Hotel bookings in August**: the actual average price was **€190.71**, whereas the model predicted only **€141.43**, because it applied the same August uplift to both City and Resort hotels. *(Note: Adding a `hotel_month` interaction feature fixes this gap, bringing the Resort August prediction to **€188.31**.)*

I recommend using this model as a **pricing guide rather than an automated pricing engine**, especially during peak summer months.

---

## 3. Guest Segments

Using unsupervised clustering ($k = 4$), we identified four distinct guest groups among completed stays:

| Segment | Bookings | Recommended Marketing Action |
| :--- | :---: | :--- |
| **Budget Short-Stay Guests** | 44,609 | Offer targeted discounts for direct bookings and short stays. |
| **Summer Holidaymakers** | 13,140 | Launch early-booking summer packages. |
| **Long-Stay Planners** | 9,988 | Offer multi-night stay discounts and promote add-on services. |
| **Family Holiday Guests** | 5,682 | Promote family bundles and children's activities. |

---

## 4. Operational Warning

Before deploying any of these models into live operations, verify their performance on fresh bookings and enforce strict checks ensuring they **only consume fields available at booking time**. Relying on leaked post-booking data or unmonitored predictions can directly cause empty rooms, lost revenue, or guests arriving without an available room.
